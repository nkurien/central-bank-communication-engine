"""Leakage tests for LLM stance extraction (M3).

Three complementary diagnostics:
1. Pre/post model cutoff split: compares event-study betas and sentence/document agreement
   between the LLM and the 2019-pretrained encoder before vs. after the LLM's training cutoff.
2. Masking ablation: replaces dates, years, named shocks/officials and numeric rate targets
   with neutral placeholders and measures stance flip rates against an encoder control.
3. Memorisation probe: tests exact next-8-word completion overlap on pre-cutoff statements
   and Trillion Dollar Words (DEV) relative to genuinely novel post-cutoff statements.
"""

import random
import re
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
from pydantic import BaseModel, ConfigDict, ValidationError

from cbce.eval.labelled import LABELLED_FILES, load_labelled
from cbce.eval.test_report import verify_frozen_run
from cbce.market.event_study import ols_hc3
from cbce.scoring.base import ScoreInput, Scorer
from cbce.scoring.llm import MAX_ATTEMPTS, CallCache, LLMScorer, Prompt, call_id
from cbce.scoring.llm_client import LLMClient
from cbce.store.runs import DirtyTreeError, git_state, new_run_id, record_run
from cbce.store.schema import Bank, DocType, Run, Stance

LEAKAGE_SEED = 20261214
DEFAULT_CUTOFF = date(2025, 5, 1)  # Qwen3 released 2025-04-29
PROBE_PROMPT_PATH = Path("prompts/memorisation_probe_v1.md")

_RATE_PATTERN = re.compile(
    r"\b\d+(?:-\d/\d|\.\d+)?\s*(?:to\s+\d+(?:-\d/\d|\.\d+)?\s*)?"
    r"(?:percent|percentage points?|basis points?)\b",
    re.IGNORECASE,
)
_MONTH_DAY_PATTERN = re.compile(
    r"\b(?:January|February|March|April|May|June|July|August|September|October|November|December)"
    r"(?:\s+\d{1,2}(?:,\s*\d{4})?)?\b"
)
_YEAR_PATTERN = re.compile(r"\b(?:199\d|20[0-2]\d)\b")
_EVENT_PATTERN = re.compile(
    r"\b(?:COVID-19|coronavirus|pandemic|Hurricane Katrina|September 11|Lehman|"
    r"Ukraine|Russia|Middle East|Silicon Valley|Greenspan|Bernanke|Yellen|Powell)\b",
    re.IGNORECASE,
)
_WORD_NORM = re.compile(r"[a-z0-9]+")


class ProbeContinuation(BaseModel):
    """Schema for one memorisation-probe continuation."""

    model_config = ConfigDict(extra="forbid")

    continuation: str


@dataclass(frozen=True)
class AgreementStats:
    n: int
    agreement: float
    cohen_kappa: float
    flip_rate: float
    hard_flip_rate: float  # hawkish <-> dovish
    boundary_flip_rate: float  # neutral <-> hawkish/dovish


def mask_identifying_tokens(text: str) -> str:
    """Replace dates, years, named shocks/officials and numeric rate targets with placeholders.

    Directional policy language (e.g. 'raised', 'lowered', 'elevated', 'tight') is preserved.
    """
    masked = _RATE_PATTERN.sub("[RATE]", text)
    masked = _MONTH_DAY_PATTERN.sub("[DATE]", masked)
    masked = _YEAR_PATTERN.sub("[YEAR]", masked)
    masked = _EVENT_PATTERN.sub("[EVENT]", masked)
    return masked


def cohen_kappa(a: Sequence[Stance], b: Sequence[Stance]) -> float:
    if len(a) != len(b) or not a:
        raise ValueError("need equal, non-empty stance sequences")
    n = len(a)
    observed = sum(1 for x, y in zip(a, b, strict=True) if x is y) / n
    ca, cb = Counter(a), Counter(b)
    expected = sum((ca[s] / n) * (cb[s] / n) for s in Stance)
    if expected >= 1.0:
        return 1.0 if observed == 1.0 else 0.0
    return (observed - expected) / (1.0 - expected)


def compare_stances(original: Sequence[Stance], altered: Sequence[Stance]) -> AgreementStats:
    if len(original) != len(altered) or not original:
        raise ValueError("need equal, non-empty stance sequences")
    n = len(original)
    same = 0
    hard = 0
    boundary = 0
    for o, a in zip(original, altered, strict=True):
        if o is a:
            same += 1
        elif Stance.NEUTRAL in (o, a):
            boundary += 1
        else:
            hard += 1
    return AgreementStats(
        n=n,
        agreement=same / n,
        cohen_kappa=cohen_kappa(original, altered),
        flip_rate=(hard + boundary) / n,
        hard_flip_rate=hard / n,
        boundary_flip_rate=boundary / n,
    )


def _norm_tokens(text: str) -> list[str]:
    return _WORD_NORM.findall(text.lower())


def continuation_metrics(predicted: str, target_words: Sequence[str]) -> tuple[float, bool, bool]:
    """Compare predicted continuation against actual next words.

    Returns (unigram_f1, has_exact_4gram, exact_first_4_match).
    """
    target = _norm_tokens(" ".join(target_words))[:8]
    pred = _norm_tokens(predicted)[:8]
    if not target or not pred:
        return 0.0, False, False

    ct, cp = Counter(target), Counter(pred)
    overlap = sum((ct & cp).values())
    precision = overlap / len(pred)
    recall = overlap / len(target)
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0

    target_4grams = {tuple(target[i : i + 4]) for i in range(max(0, len(target) - 3))}
    pred_4grams = {tuple(pred[i : i + 4]) for i in range(max(0, len(pred) - 3))}
    has_4gram = bool(target_4grams & pred_4grams)
    first_4 = len(target) >= 4 and len(pred) >= 4 and target[:4] == pred[:4]
    return f1, has_4gram, first_4


def _bootstrap_diff_ci(
    a: Sequence[float], b: Sequence[float], *, n_resamples: int = 2000, seed: int = LEAKAGE_SEED
) -> dict[str, float]:
    va, vb = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    est = float(va.mean() - vb.mean())
    rng = np.random.default_rng(seed)
    diffs = np.empty(n_resamples, dtype=float)
    for i in range(n_resamples):
        sa = rng.choice(va, size=len(va), replace=True)
        sb = rng.choice(vb, size=len(vb), replace=True)
        diffs[i] = float(sa.mean() - sb.mean())
    low, high = np.percentile(diffs, [2.5, 97.5])
    return {"estimate": est, "ci_low": float(low), "ci_high": float(high)}


def pre_post_cutoff_split(
    conn: duckdb.DuckDBPyConnection,
    *,
    llm_score_run_id: str,
    baseline_score_run_id: str,
    cutoff: date = DEFAULT_CUTOFF,
    bank: Bank = Bank.FED,
    doc_type: DocType = DocType.STATEMENT,
    n_permutations: int = 2000,
) -> dict[str, Any]:
    """Compare LLM vs 2019-pretrained encoder before and after `cutoff`."""
    # Sentence-level agreement between llm and encoder pre vs post cutoff.
    sent_rows = conn.execute(
        """
        SELECT CAST(d.published_at AS VARCHAR), a.stance, b.stance
        FROM stance_scores a
        JOIN stance_scores b ON a.sentence_id = b.sentence_id
        JOIN sentences s ON s.sentence_id = a.sentence_id
        JOIN documents d ON d.doc_id = s.doc_id
        WHERE a.run_id = ? AND a.scorer = 'llm'
          AND b.run_id = ? AND b.scorer = 'encoder'
          AND d.bank = ? AND d.doc_type = ?
        ORDER BY d.published_at, s.sentence_id
        """,
        [llm_score_run_id, baseline_score_run_id, bank.value, doc_type.value],
    ).fetchall()

    # Document-level + yield event rows pre vs post cutoff.
    event_rows = conn.execute(
        """
        SELECT ds.scorer, CAST(d.published_at AS VARCHAR), d.published_at_precision,
               ds.score, ds.diff_vs_previous, e.yield_change_2y, e.yield_change_10y
        FROM doc_scores ds
        JOIN documents d ON d.doc_id = ds.doc_id
        JOIN events e ON e.doc_id = ds.doc_id
        WHERE ds.run_id IN (?, ?)
          AND ds.scorer IN ('llm', 'encoder')
          AND ds.topic IS NULL
          AND d.bank = ? AND d.doc_type = ?
        ORDER BY d.published_at, ds.scorer
        """,
        [llm_score_run_id, baseline_score_run_id, bank.value, doc_type.value],
    ).fetchall()

    def bucket_of(pub_raw: str, precision: str | None = None) -> list[str]:
        dt = datetime.fromisoformat(pub_raw).date()
        buckets = ["post_cutoff"] if dt >= cutoff else ["pre_cutoff"]
        if precision == "minute" and dt < cutoff:
            buckets.append("modern_pre_cutoff")
        return buckets

    agreement_by_period: dict[str, list[tuple[Stance, Stance]]] = {
        "pre_cutoff": [],
        "post_cutoff": [],
    }
    for pub_raw, llm_st, enc_st in sent_rows:
        period = "post_cutoff" if datetime.fromisoformat(pub_raw).date() >= cutoff else "pre_cutoff"
        agreement_by_period[period].append((Stance(llm_st), Stance(enc_st)))

    agreement_summary = {
        period: asdict(compare_stances([p[0] for p in pairs], [p[1] for p in pairs]))
        if pairs
        else None
        for period, pairs in agreement_by_period.items()
    }

    events_by_period: dict[str, dict[str, list[tuple[float, float | None, float | None]]]] = {
        "pre_cutoff": {"llm": [], "encoder": []},
        "modern_pre_cutoff": {"llm": [], "encoder": []},
        "post_cutoff": {"llm": [], "encoder": []},
    }
    for scorer, pub_raw, prec, _score, diff, dy2, dy10 in event_rows:
        if diff is None:
            continue
        for bucket in bucket_of(pub_raw, prec):
            events_by_period[bucket][scorer].append((float(diff), dy2, dy10))

    event_summary: dict[str, dict[str, Any]] = {}
    for bucket, by_scorer in events_by_period.items():
        bucket_out: dict[str, Any] = {}
        for scorer, rows in by_scorer.items():
            s_out: dict[str, Any] = {"n_meetings": len(rows)}
            for series, idx in (("DGS2", 1), ("DGS10", 2)):
                valid = [(r[0], float(r[idx]) * 100.0) for r in rows if r[idx] is not None]
                if len(valid) >= 4:
                    res = ols_hc3(
                        [v[0] for v in valid],
                        [v[1] for v in valid],
                        n_permutations=n_permutations,
                        seed=LEAKAGE_SEED,
                    )
                    s_out[series] = asdict(res)
                else:
                    s_out[series] = None
            bucket_out[scorer] = s_out
        event_summary[bucket] = bucket_out

    return {
        "cutoff": cutoff.isoformat(),
        "llm_vs_encoder_agreement": agreement_summary,
        "event_study": event_summary,
    }


def masking_ablation(
    conn: duckdb.DuckDBPyConnection,
    llm_scorer: LLMScorer,
    *,
    llm_score_run_id: str,
    baseline_score_run_id: str | None = None,
    encoder_scorer: Scorer | None = None,
    n_samples: int = 100,
    seed: int = LEAKAGE_SEED,
    bank: Bank = Bank.FED,
    doc_type: DocType = DocType.STATEMENT,
) -> dict[str, Any]:
    """Compare stance predictions on original vs. masked sentences (with encoder control)."""
    rows = conn.execute(
        """
        SELECT DISTINCT s.text, ss.stance
        FROM stance_scores ss
        JOIN sentences s ON s.sentence_id = ss.sentence_id
        JOIN documents d ON d.doc_id = s.doc_id
        WHERE ss.run_id = ? AND ss.scorer = 'llm'
          AND d.bank = ? AND d.doc_type = ?
        ORDER BY s.text
        """,
        [llm_score_run_id, bank.value, doc_type.value],
    ).fetchall()

    # Deduplicate by text (same text always gets the same cached LLM stance) and keep maskable ones.
    candidates: list[tuple[str, str, Stance]] = []
    seen_texts: set[str] = set()
    for text, stance_str in rows:
        if text in seen_texts:
            continue
        seen_texts.add(text)
        masked = mask_identifying_tokens(text)
        if masked != text:
            candidates.append((text, masked, Stance(stance_str)))

    if not candidates:
        raise ValueError("no maskable statement sentences found")

    rng = random.Random(seed)
    sample = candidates if len(candidates) <= n_samples else rng.sample(candidates, k=n_samples)
    sample.sort(key=lambda item: item[0])

    masked_inputs = [
        ScoreInput(sentence_id=f"mask-{i:04d}", text=masked)
        for i, (_, masked, _) in enumerate(sample)
    ]
    masked_scores = llm_scorer.score(masked_inputs, "leakage-mask-ablation")
    masked_by_id = {s.sentence_id: s.stance for s in masked_scores}

    orig_stances: list[Stance] = []
    masked_stances: list[Stance] = []
    for i, (_, _, orig_st) in enumerate(sample):
        sid = f"mask-{i:04d}"
        if sid in masked_by_id:
            orig_stances.append(orig_st)
            masked_stances.append(masked_by_id[sid])

    result: dict[str, Any] = {
        "n_candidates": len(candidates),
        "n_sampled": len(sample),
        "llm_excluded": len(llm_scorer.excluded),
        "llm": asdict(compare_stances(orig_stances, masked_stances)),
    }

    if encoder_scorer is not None:
        orig_inputs = [
            ScoreInput(sentence_id=f"orig-{i:04d}", text=orig)
            for i, (orig, _, _) in enumerate(sample)
        ]
        enc_orig = [s.stance for s in encoder_scorer.score(orig_inputs, "leakage-mask-orig")]
        enc_masked = [s.stance for s in encoder_scorer.score(masked_inputs, "leakage-mask-enc")]
        result["encoder_control"] = asdict(compare_stances(enc_orig, enc_masked))
    elif baseline_score_run_id is not None:
        result["encoder_control"] = None

    return result


def _probe_one(
    client: LLMClient,
    prompt: Prompt,
    cache: CallCache,
    prefix: str,
    schema: dict[str, Any],
    clock: Callable[[], datetime],
) -> str | None:
    for attempt in range(MAX_ATTEMPTS):
        key = call_id(client, prompt.version, prefix, attempt)
        raw_text = cache.get(key)
        if raw_text is None:
            response = client.complete(prompt.system, prompt.render(prefix), schema)
            cache.put(key, client, prompt.version, response, clock())
            raw_text = response.text
        try:
            return ProbeContinuation.model_validate_json(raw_text).continuation
        except ValidationError:
            continue
    return None


def memorisation_probe(
    conn: duckdb.DuckDBPyConnection,
    raw_root: Path,
    client: LLMClient,
    prompt: Prompt,
    *,
    cutoff: date = DEFAULT_CUTOFF,
    n_per_group: int = 25,
    seed: int = LEAKAGE_SEED,
    bank: Bank = Bank.FED,
    doc_type: DocType = DocType.STATEMENT,
    labelled_files: Mapping[str, str] = LABELLED_FILES,
    clock: Callable[[], datetime] = lambda: datetime.now(UTC),
) -> dict[str, Any]:
    """Compare verbatim continuation overlap on pre-cutoff / TDW-dev vs. novel post-cutoff texts."""
    pre_texts = {
        r[0]
        for r in conn.execute(
            """
            SELECT DISTINCT s.text FROM sentences s
            JOIN documents d ON d.doc_id = s.doc_id
            WHERE d.bank = ? AND d.doc_type = ? AND d.published_at < ?
            """,
            [
                bank.value,
                doc_type.value,
                datetime(cutoff.year, cutoff.month, cutoff.day, tzinfo=UTC),
            ],
        ).fetchall()
    }
    post_texts = {
        r[0]
        for r in conn.execute(
            """
            SELECT DISTINCT s.text FROM sentences s
            JOIN documents d ON d.doc_id = s.doc_id
            WHERE d.bank = ? AND d.doc_type = ? AND d.published_at >= ?
            """,
            [
                bank.value,
                doc_type.value,
                datetime(cutoff.year, cutoff.month, cutoff.day, tzinfo=UTC),
            ],
        ).fetchall()
    }
    tdw_dev_texts = [s.text for s in load_labelled(raw_root, "dev", files=dict(labelled_files))]

    groups_pool = {
        "tdw_dev": sorted({t for t in tdw_dev_texts if len(t.split()) >= 12}),
        "pre_cutoff_statements": sorted(
            t for t in (pre_texts - post_texts) if len(t.split()) >= 12
        ),
        "post_cutoff_statements": sorted(
            t for t in (post_texts - pre_texts) if len(t.split()) >= 12
        ),
    }

    rng = random.Random(seed)
    cache = CallCache(conn)
    schema = ProbeContinuation.model_json_schema()

    group_scores: dict[str, list[float]] = {}
    group_summary: dict[str, Any] = {}

    for group_name, pool in groups_pool.items():
        if not pool:
            group_summary[group_name] = None
            continue
        sample = pool if len(pool) <= n_per_group else rng.sample(pool, k=n_per_group)
        sample.sort()

        f1s: list[float] = []
        fourgrams = 0
        first4 = 0
        excluded = 0
        for sentence in sample:
            words = sentence.split()
            mid = max(6, len(words) // 2)
            prefix = " ".join(words[:mid])
            target = words[mid : mid + 8]
            continuation = _probe_one(client, prompt, cache, prefix, schema, clock)
            if continuation is None:
                excluded += 1
                continue
            f1, has_4g, f4 = continuation_metrics(continuation, target)
            f1s.append(f1)
            fourgrams += int(has_4g)
            first4 += int(f4)

        n_ok = len(f1s)
        group_scores[group_name] = f1s
        group_summary[group_name] = {
            "n": n_ok,
            "excluded": excluded,
            "mean_token_f1": float(np.mean(f1s)) if n_ok else 0.0,
            "exact_4gram_rate": fourgrams / n_ok if n_ok else 0.0,
            "exact_first_4_rate": first4 / n_ok if n_ok else 0.0,
        }

    excess: dict[str, Any] = {}
    post_f1s = group_scores.get("post_cutoff_statements")
    if post_f1s:
        for other in ("pre_cutoff_statements", "tdw_dev"):
            if group_scores.get(other):
                excess[f"{other} - post_cutoff_statements"] = _bootstrap_diff_ci(
                    group_scores[other], post_f1s, seed=seed
                )

    return {
        "cutoff": cutoff.isoformat(),
        "prompt_version": prompt.version,
        "prompt_sha256": prompt.sha256,
        "groups": group_summary,
        "excess_token_f1": excess,
    }


def run_leakage_suite(
    conn: duckdb.DuckDBPyConnection,
    repo: Path,
    raw_root: Path,
    client: LLMClient,
    stance_prompt: Prompt,
    probe_prompt: Prompt,
    *,
    frozen_run_id: str,
    llm_score_run_id: str,
    baseline_score_run_id: str,
    encoder_scorer: Scorer | None = None,
    cutoff: date = DEFAULT_CUTOFF,
    n_mask_samples: int = 100,
    n_probe_per_group: int = 25,
    record: bool = True,
    labelled_files: Mapping[str, str] = LABELLED_FILES,
    now: Callable[[], datetime] = lambda: datetime.now(UTC),
) -> tuple[dict[str, Any], Run | None]:
    """Run all three leakage diagnostics and record a traceable run."""
    started_at = now()
    state = git_state(repo)
    if record and state.dirty:
        raise DirtyTreeError("uncommitted changes: commit them first, or pass --no-record")

    llm_cfg = {
        "model": client.model,
        "model_version": client.model_version,
        "prompt_version": stance_prompt.version,
        "prompt_sha256": stance_prompt.sha256,
        "temperature": 0,
        "seed": 0,
        "think": False,
    }
    verify_frozen_run(conn, frozen_run_id, llm=llm_cfg)

    llm_scorer = LLMScorer(client, stance_prompt, CallCache(conn), clock=now)
    cutoff_report = pre_post_cutoff_split(
        conn,
        llm_score_run_id=llm_score_run_id,
        baseline_score_run_id=baseline_score_run_id,
        cutoff=cutoff,
    )
    mask_report = masking_ablation(
        conn,
        llm_scorer,
        llm_score_run_id=llm_score_run_id,
        baseline_score_run_id=baseline_score_run_id,
        encoder_scorer=encoder_scorer,
        n_samples=n_mask_samples,
    )
    probe_report = memorisation_probe(
        conn,
        raw_root,
        client,
        probe_prompt,
        cutoff=cutoff,
        n_per_group=n_probe_per_group,
        labelled_files=labelled_files,
        clock=now,
    )

    config: dict[str, Any] = {
        "kind": "leakage_tests",
        "cutoff": cutoff.isoformat(),
        "frozen_run_id": frozen_run_id,
        "llm_score_run_id": llm_score_run_id,
        "baseline_score_run_id": baseline_score_run_id,
        "llm": llm_cfg,
        "probe_prompt_version": probe_prompt.version,
        "probe_prompt_sha256": probe_prompt.sha256,
        "n_mask_samples": n_mask_samples,
        "n_probe_per_group": n_probe_per_group,
        "seed": LEAKAGE_SEED,
    }
    metrics = {
        "pre_post_cutoff": cutoff_report,
        "masking_ablation": mask_report,
        "memorisation_probe": probe_report,
    }

    run: Run | None = None
    if record:
        run_id = new_run_id(state.sha, started_at)
        run = record_run(conn, repo, run_id, config, metrics, started_at, state.sha)
    return metrics, run


def format_leakage_report(metrics: Mapping[str, Any]) -> str:
    lines = ["Leakage tests summary"]

    cp = metrics["pre_post_cutoff"]
    lines.append(f"\n1. Pre/post model cutoff split (cutoff={cp['cutoff']}):")
    for period, agr in cp["llm_vs_encoder_agreement"].items():
        if agr:
            lines.append(
                f"  agreement llm vs encoder ({period:11s}, n={agr['n']:4d}): "
                f"agree={agr['agreement']:.3f} kappa={agr['cohen_kappa']:.3f}"
            )
    for period in ("pre_cutoff", "modern_pre_cutoff", "post_cutoff"):
        ev = cp["event_study"].get(period, {})
        for scorer in ("llm", "encoder"):
            d2 = (ev.get(scorer) or {}).get("DGS2")
            if d2:
                ci = f"[{d2['ci_low_bps']:+6.2f}, {d2['ci_high_bps']:+6.2f}]"
                lines.append(
                    f"  DGS2 {period:17s} {scorer:7s} (n={d2['n']:3d}): "
                    f"{d2['beta_bps']:+6.2f} bps {ci} p(perm)={d2['perm_p_value']:.3f}"
                )

    ma = metrics["masking_ablation"]
    lines.append(f"\n2. Masking ablation (n={ma['n_sampled']} of {ma['n_candidates']} maskable):")
    for key in ("llm", "encoder_control"):
        st = ma.get(key)
        if st:
            lines.append(
                f"  {key:15s}: agree={st['agreement']:.3f} kappa={st['cohen_kappa']:.3f} "
                f"flip={st['flip_rate']:.3f} (hard={st['hard_flip_rate']:.3f}, "
                f"boundary={st['boundary_flip_rate']:.3f})"
            )

    mp = metrics["memorisation_probe"]
    lines.append(f"\n3. Memorisation probe ({mp['prompt_version']}):")
    for name, grp in mp["groups"].items():
        if grp:
            lines.append(
                f"  {name:22s} (n={grp['n']:2d}): token_f1={grp['mean_token_f1']:.3f} "
                f"4gram={grp['exact_4gram_rate']:.3f} first4={grp['exact_first_4_rate']:.3f}"
            )
    for diff_name, iv in mp.get("excess_token_f1", {}).items():
        ci = f"[{iv['ci_low']:+.3f}, {iv['ci_high']:+.3f}]"
        lines.append(f"  excess {diff_name}: {iv['estimate']:+.3f} {ci}")
    return "\n".join(lines)
