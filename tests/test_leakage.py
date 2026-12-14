import json
import subprocess
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import duckdb
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from cbce.eval.leakage import (
    PROBE_PROMPT_PATH,
    cohen_kappa,
    compare_stances,
    continuation_metrics,
    format_leakage_report,
    mask_identifying_tokens,
    masking_ablation,
    memorisation_probe,
    pre_post_cutoff_split,
    run_leakage_suite,
)
from cbce.eval.test_report import FrozenRunError
from cbce.scoring.llm import CallCache, LLMScorer, Prompt
from cbce.scoring.llm_client import LLMResponse
from cbce.store import raw
from cbce.store.ddl import create_schema
from cbce.store.runs import DirtyTreeError, canonical_json, config_hash
from cbce.store.schema import Stance, StanceScore, Topic

NY = ZoneInfo("America/New_York")
NOW = datetime(2026, 12, 14, tzinfo=UTC)
STANCE_PROMPT = Prompt(version="stance_v2", system="sys", user_template="Sentence: {sentence}")
PROBE_PROMPT = Prompt(
    version="memorisation_probe_v1", system="probe", user_template="Opening: {sentence}"
)
FROZEN_LLM = {
    "model": "qwen3:4b",
    "model_version": "digest-1",
    "prompt_version": "stance_v2",
    "prompt_sha256": STANCE_PROMPT.sha256,
    "temperature": 0,
    "seed": 0,
    "think": False,
}


def git(repo: Path, *args: str) -> None:
    subprocess.run(
        ["git", "-C", str(repo), "-c", "commit.gpgsign=false", *args],
        check=True,
        capture_output=True,
    )


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    path = tmp_path / "repo"
    path.mkdir()
    git(path, "init", "-q")
    git(path, "config", "user.email", "t@example.test")
    git(path, "config", "user.name", "T")
    (path / "code.py").write_text("x = 1\n")
    git(path, "add", ".")
    git(path, "commit", "-q", "-m", "initial")
    return path


def test_shipped_probe_prompt_loads() -> None:
    prompt = Prompt.load(Path(__file__).parent.parent / PROBE_PROMPT_PATH)
    assert prompt.version == "memorisation_probe_v1"
    assert prompt.user_template.count("{sentence}") == 1


def test_mask_identifying_tokens_strips_dates_years_shocks_and_rates_but_keeps_direction() -> None:
    text = (
        "In March 2020, amid the COVID-19 pandemic, the Committee lowered the federal funds "
        "rate by 100 basis points to 0 to 1/4 percent."
    )
    masked = mask_identifying_tokens(text)

    assert "March" not in masked and "2020" not in masked
    assert "COVID-19" not in masked and "pandemic" not in masked
    assert "100 basis points" not in masked and "0 to 1/4 percent" not in masked
    assert "lowered" in masked  # directional verb preserved
    assert "[DATE]" in masked and "[EVENT]" in masked and "[RATE]" in masked


def test_compare_stances_separates_hard_and_boundary_flips() -> None:
    orig = [Stance.HAWKISH, Stance.HAWKISH, Stance.DOVISH, Stance.NEUTRAL]
    alt = [Stance.HAWKISH, Stance.DOVISH, Stance.NEUTRAL, Stance.NEUTRAL]

    stats = compare_stances(orig, alt)

    assert stats.n == 4
    assert stats.agreement == pytest.approx(0.5)
    assert stats.flip_rate == pytest.approx(0.5)
    assert stats.hard_flip_rate == pytest.approx(0.25)
    assert stats.boundary_flip_rate == pytest.approx(0.25)
    assert cohen_kappa(orig, orig) == pytest.approx(1.0)


def test_continuation_metrics_scores_exact_and_disjoint_completions() -> None:
    target = ["decided", "to", "maintain", "the", "target", "range", "for", "rates"]
    f1_exact, g4_exact, p4_exact = continuation_metrics(
        "decided to maintain the target range for rates", target
    )
    f1_miss, g4_miss, p4_miss = continuation_metrics(
        "completely unrelated words about weather today here now", target
    )

    assert (f1_exact, g4_exact, p4_exact) == (pytest.approx(1.0), True, True)
    assert (f1_miss, g4_miss, p4_miss) == (0.0, False, False)


@pytest.fixture
def leakage_fixture(tmp_path: Path):
    conn = duckdb.connect(":memory:")
    create_schema(conn)
    raw_root = tmp_path / "raw"

    # Seed frozen dev run.
    dev_cfg = {"split": "years-mod4-eq2-v1", "scorers": {"llm": FROZEN_LLM}}
    conn.execute(
        "INSERT INTO runs VALUES (?, ?, ?, ?, ?)",
        [
            "run-dev-frozen",
            "a" * 40,
            config_hash(dev_cfg),
            NOW,
            canonical_json({"config": dev_cfg, "metrics": {}}),
        ],
    )

    # Seed 5 pre-cutoff (2024) and 5 post-cutoff (2025-06..2026) statements with events & scores.
    pre_dates = [
        date(2024, 1, 31),
        date(2024, 3, 20),
        date(2024, 5, 1),
        date(2024, 6, 12),
        date(2024, 7, 31),
    ]
    post_dates = [
        date(2025, 6, 18),
        date(2025, 7, 30),
        date(2025, 9, 17),
        date(2025, 10, 29),
        date(2025, 12, 10),
    ]
    all_dates = pre_dates + post_dates

    for i, dt in enumerate(all_dates):
        doc_id = f"doc-{i:02d}"
        ts = datetime(dt.year, dt.month, dt.day, 14, 0, tzinfo=NY)
        conn.execute(
            "INSERT INTO documents VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            [doc_id, "fed", "statement", ts, "minute", ts, f"https://ex/{i}", f"raw/{i}", NOW],
        )
        sid = f"s-{i:02d}"
        text = (
            f"In March {dt.year}, at meeting {i}, the Committee raised the target range by "
            f"25 basis points to {4 + (i % 2)} percent amid firm growth."
        )
        conn.execute("INSERT INTO sentences VALUES (?, ?, ?, ?, ?)", [sid, doc_id, 0, text, None])
        stance = Stance.HAWKISH if i % 2 == 0 else Stance.DOVISH
        score = 1.0 if stance is Stance.HAWKISH else -1.0
        diff = None if i == 0 else (2.0 if stance is Stance.HAWKISH else -2.0)
        conn.execute(
            "INSERT INTO stance_scores VALUES (?, ?, ?, ?, ?, ?, ?)",
            [sid, "llm", Topic.INFLATION.value, stance.value, 0.9, "raised", "run-llm"],
        )
        conn.execute(
            "INSERT INTO stance_scores VALUES (?, ?, ?, ?, ?, ?, ?)",
            [sid, "encoder", Topic.OTHER.value, stance.value, 0.8, None, "run-base"],
        )
        conn.execute(
            "INSERT INTO doc_scores VALUES (?, ?, ?, ?, ?, ?)",
            [doc_id, "llm", None, score, diff, "run-llm"],
        )
        conn.execute(
            "INSERT INTO doc_scores VALUES (?, ?, ?, ?, ?, ?)",
            [doc_id, "encoder", None, score, diff, "run-base"],
        )
        conn.execute(
            "INSERT INTO events VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            [
                f"fed-{doc_id}",
                "fed",
                doc_id,
                ts,
                dt - timedelta(days=1),
                dt,
                0.05 if i % 2 == 0 else -0.04,
                0.03 if i % 2 == 0 else -0.02,
            ],
        )

    # Seed synthetic TDW dev parquet in raw store (year 2020 is dev under years-mod4-eq2-v1).
    tdw_rows = [
        (
            i,
            f"Inflation pressures in quarter {i} remained notably elevated across core services.",
            2020,
            1,
        )
        for i in range(6)
    ]
    index, sentence, year, label = zip(*tdw_rows, strict=True)
    sink = pa.BufferOutputStream()
    pq.write_table(
        pa.table({"index": index, "sentence": sentence, "year": year, "label": label}), sink
    )
    digest = raw.put(raw_root, sink.getvalue().to_pybytes())[0]
    return conn, raw_root, {"train": digest}


class FakeLeakageClient:
    model = "qwen3:4b"
    model_version = "digest-1"

    def __init__(self) -> None:
        self.calls = 0

    def complete(self, system: str, user: str, schema: dict) -> LLMResponse:
        self.calls += 1
        if "continuation" in schema.get("properties", {}):
            return LLMResponse(
                text=json.dumps({"continuation": "by 25 basis points to 4 percent amid"}),
                tokens=12,
            )
        return LLMResponse(
            text=json.dumps(
                {
                    "topic": "inflation",
                    "stance": "hawkish",
                    "confidence": 0.9,
                    "evidence": "raised",
                }
            ),
            tokens=15,
        )


def test_pre_post_cutoff_split_computes_agreement_and_event_betas(leakage_fixture) -> None:
    conn, _, _ = leakage_fixture

    report = pre_post_cutoff_split(
        conn,
        llm_score_run_id="run-llm",
        baseline_score_run_id="run-base",
        cutoff=date(2025, 5, 1),
        n_permutations=100,
    )

    assert report["llm_vs_encoder_agreement"]["pre_cutoff"]["agreement"] == pytest.approx(1.0)
    assert report["llm_vs_encoder_agreement"]["post_cutoff"]["agreement"] == pytest.approx(1.0)
    assert report["event_study"]["pre_cutoff"]["llm"]["DGS2"]["n"] == 4
    assert report["event_study"]["post_cutoff"]["llm"]["DGS2"]["n"] == 5


def test_masking_ablation_caches_calls_and_supports_encoder_control(leakage_fixture) -> None:
    conn, _, _ = leakage_fixture
    client = FakeLeakageClient()
    scorer = LLMScorer(client, STANCE_PROMPT, CallCache(conn), clock=lambda: NOW)

    class ConstEncoder:
        name = "encoder"

        def score(self, items, run_id):
            return [
                StanceScore(
                    sentence_id=i.sentence_id,
                    scorer="encoder",
                    topic=Topic.OTHER,
                    stance=Stance.HAWKISH,
                    confidence=0.9,
                    run_id=run_id,
                )
                for i in items
            ]

    report = masking_ablation(
        conn,
        scorer,
        llm_score_run_id="run-llm",
        encoder_scorer=ConstEncoder(),
        n_samples=6,
    )
    calls_after_first = client.calls
    # Re-running uses the llm_calls cache and makes zero new calls.
    masking_ablation(conn, scorer, llm_score_run_id="run-llm", n_samples=6)

    assert client.calls == calls_after_first
    assert report["n_sampled"] == 6
    assert report["encoder_control"]["flip_rate"] == 0.0


def test_memorisation_probe_compares_pre_tdw_and_post_groups(leakage_fixture) -> None:
    conn, raw_root, files = leakage_fixture
    client = FakeLeakageClient()

    report = memorisation_probe(
        conn,
        raw_root,
        client,
        PROBE_PROMPT,
        cutoff=date(2025, 5, 1),
        n_per_group=5,
        labelled_files=files,
        clock=lambda: NOW,
    )

    assert set(report["groups"]) == {"tdw_dev", "pre_cutoff_statements", "post_cutoff_statements"}
    assert report["groups"]["post_cutoff_statements"]["n"] == 5
    assert "pre_cutoff_statements - post_cutoff_statements" in report["excess_token_f1"]


def test_run_leakage_suite_records_clean_run_and_refuses_dirty_tree(
    repo: Path, leakage_fixture
) -> None:
    conn, raw_root, files = leakage_fixture
    client = FakeLeakageClient()

    metrics, run = run_leakage_suite(
        conn,
        repo,
        raw_root,
        client,
        STANCE_PROMPT,
        PROBE_PROMPT,
        frozen_run_id="run-dev-frozen",
        llm_score_run_id="run-llm",
        baseline_score_run_id="run-base",
        n_mask_samples=5,
        n_probe_per_group=5,
        labelled_files=files,
    )

    assert run is not None
    assert "Leakage tests summary" in format_leakage_report(metrics)

    # Unverified frozen run is refused.
    with pytest.raises(FrozenRunError):
        run_leakage_suite(
            conn,
            repo,
            raw_root,
            client,
            STANCE_PROMPT,
            PROBE_PROMPT,
            frozen_run_id="run-missing",
            llm_score_run_id="run-llm",
            baseline_score_run_id="run-base",
            labelled_files=files,
        )

    # Dirty tree is refused.
    (repo / "code.py").write_text("x = 2\n")
    with pytest.raises(DirtyTreeError):
        run_leakage_suite(
            conn,
            repo,
            raw_root,
            client,
            STANCE_PROMPT,
            PROBE_PROMPT,
            frozen_run_id="run-dev-frozen",
            llm_score_run_id="run-llm",
            baseline_score_run_id="run-base",
            labelled_files=files,
        )
