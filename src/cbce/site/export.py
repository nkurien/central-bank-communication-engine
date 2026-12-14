"""Export run-traceable JSON files for the static site (`site/data/`).

Hard rule 8: every exported figure traces to a recorded `run_id`, `git_sha`, and `config_hash`,
and cross-run consistency (matching frozen prompt/model hashes and single test run) is verified.
Licence rule: no sentences from "Trillion Dollar Words" (CC BY-NC 4.0) are ever exported.
Only public Federal Reserve statement texts and aggregate metrics are written.
"""

import json
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import duckdb

from cbce.diff.redline import diff_statements
from cbce.store.schema import Bank, DocType, Sentence

NEW_YORK = ZoneInfo("America/New_York")


@dataclass(frozen=True)
class SiteRunSelection:
    dev_run_id: str | None
    test_run_id: str
    baseline_score_run_id: str
    llm_score_run_id: str
    event_study_run_id: str
    leakage_run_id: str | None
    dev_calibration_run_id: str | None = None


@dataclass(frozen=True)
class ExportReport:
    output_dir: Path
    files: tuple[str, ...]
    statements: int
    runs: SiteRunSelection


def _load_runs(conn: duckdb.DuckDBPyConnection) -> list[dict[str, Any]]:
    rows = conn.execute(
        """
        SELECT run_id, git_sha, config_hash, CAST(started_at AS VARCHAR), metrics_json
        FROM runs
        ORDER BY started_at
        """
    ).fetchall()
    parsed = []
    for run_id, git_sha, config_hash, started_at, metrics_json in rows:
        blob = json.loads(metrics_json)
        parsed.append(
            {
                "run_id": run_id,
                "git_sha": git_sha,
                "config_hash": config_hash,
                "started_at": started_at,
                "config": blob.get("config", {}),
                "metrics": blob.get("metrics", {}),
            }
        )
    return parsed


def verify_run_consistency(runs_by_id: dict[str, dict[str, Any]], sel: SiteRunSelection) -> None:
    """Verify that the selected runs share the same frozen LLM prompt/weights and lineage.

    Fails closed: missing LLM config fields, missing `score_run_ids`, or missing leakage run
    references are refused rather than silently skipped.
    """
    test_cfg = runs_by_id[sel.test_run_id]["config"]
    llm_score_cfg = runs_by_id[sel.llm_score_run_id]["config"]
    event_cfg = runs_by_id[sel.event_study_run_id]["config"]

    test_llm = test_cfg.get("scorers", {}).get("llm")
    score_llm = llm_score_cfg.get("scorers", {}).get("llm")
    if not isinstance(test_llm, dict) or not isinstance(score_llm, dict):
        raise ValueError(
            f"both test run ({sel.test_run_id}) and LLM score run ({sel.llm_score_run_id}) "
            "must record a scorers.llm configuration"
        )
    for field in ("model", "model_version", "prompt_version", "prompt_sha256"):
        if not test_llm.get(field) or not score_llm.get(field):
            raise ValueError(
                f"missing required LLM config field {field!r} in test run ({sel.test_run_id}) "
                f"or score run ({sel.llm_score_run_id})"
            )
        if test_llm[field] != score_llm[field]:
            raise ValueError(
                f"LLM mismatch between test run ({sel.test_run_id}) and statement score run "
                f"({sel.llm_score_run_id}) on {field}: "
                f"{test_llm[field]!r} != {score_llm[field]!r}"
            )

    ev_score_runs = set(event_cfg.get("score_run_ids") or [])
    expected_score_runs = {sel.baseline_score_run_id, sel.llm_score_run_id}
    if not ev_score_runs or not expected_score_runs.issubset(ev_score_runs):
        raise ValueError(
            f"event study run ({sel.event_study_run_id}) used {sorted(ev_score_runs)}, "
            f"which do not match exported score runs {sorted(expected_score_runs)}"
        )

    if sel.leakage_run_id:
        if sel.leakage_run_id not in runs_by_id:
            raise ValueError(f"leakage run {sel.leakage_run_id!r} not found in runs")
        lk_cfg = runs_by_id[sel.leakage_run_id]["config"]
        lk_llm_run = lk_cfg.get("llm_score_run_id")
        if not lk_llm_run or lk_llm_run != sel.llm_score_run_id:
            raise ValueError(
                f"leakage run ({sel.leakage_run_id}) references {lk_llm_run!r}, "
                f"expected {sel.llm_score_run_id!r}"
            )

    if sel.dev_calibration_run_id:
        if sel.dev_calibration_run_id not in runs_by_id:
            raise ValueError(f"calibration run {sel.dev_calibration_run_id!r} not found in runs")
        cal_llm = runs_by_id[sel.dev_calibration_run_id]["config"].get("scorers", {}).get("llm")
        if isinstance(cal_llm, dict):
            for field in ("model", "model_version", "prompt_version", "prompt_sha256"):
                if cal_llm.get(field) != test_llm[field]:
                    raise ValueError(
                        f"LLM mismatch between test run ({sel.test_run_id}) and calibration run "
                        f"({sel.dev_calibration_run_id}) on {field}"
                    )


def select_latest_runs(conn: duckdb.DuckDBPyConnection) -> SiteRunSelection:
    """Resolve and validate the recorded runs for each stage from the `runs` ledger.

    Refuses if more than one held-out test run exists (hard rule 3: the test split is read once)
    or if the latest scoring, event-study and test runs do not share the same frozen LLM config.
    """
    runs = _load_runs(conn)
    runs_by_id = {r["run_id"]: r for r in runs}

    test_runs: list[str] = []
    dev_id: str | None = None
    dev_cal_id: str | None = None
    baseline_score_id: str | None = None
    llm_score_id: str | None = None
    event_study_id: str | None = None
    leakage_id: str | None = None

    for r in runs:
        cfg = r["config"]
        kind = cfg.get("kind")
        if cfg.get("eval_split") == "test":
            test_runs.append(r["run_id"])
        elif kind == "corpus_score":
            scorers = set(cfg.get("scorers", {}))
            if "llm" in scorers:
                llm_score_id = r["run_id"]
            if "encoder" in scorers or "finbert" in scorers:
                baseline_score_id = r["run_id"]
        elif kind == "event_study":
            event_study_id = r["run_id"]
        elif kind == "leakage_tests":
            leakage_id = r["run_id"]
        elif "split" in cfg and "scorers" in cfg:
            dev_id = r["run_id"]
            scorers_m = r["metrics"].get("scorers", {})
            if any(isinstance(v, dict) and "calibration" in v for v in scorers_m.values()):
                dev_cal_id = r["run_id"]

    if len(test_runs) > 1:
        raise ValueError(
            f"expected a single held-out test run, found {len(test_runs)}: {test_runs}; "
            "pass an explicit SiteRunSelection to export"
        )
    test_id = test_runs[0] if test_runs else None

    # Prefer the exact frozen dev run referenced by the test run when present.
    if test_id:
        frozen_ref = runs_by_id[test_id]["config"].get("frozen_run_id")
        if frozen_ref and frozen_ref in runs_by_id:
            dev_id = frozen_ref

    missing = [
        name
        for name, val in (
            ("test_run_id", test_id),
            ("baseline_score_run_id", baseline_score_id),
            ("llm_score_run_id", llm_score_id),
            ("event_study_run_id", event_study_id),
        )
        if val is None
    ]
    if missing:
        raise ValueError(f"cannot export site: missing recorded runs for {', '.join(missing)}")

    assert test_id and baseline_score_id and llm_score_id and event_study_id
    sel = SiteRunSelection(
        dev_run_id=dev_id,
        test_run_id=test_id,
        baseline_score_run_id=baseline_score_id,
        llm_score_run_id=llm_score_id,
        event_study_run_id=event_study_id,
        leakage_run_id=leakage_id,
        dev_calibration_run_id=dev_cal_id if dev_cal_id != dev_id else None,
    )
    verify_run_consistency(runs_by_id, sel)
    return sel


def _write_json(path: Path, payload: Any, *, compact: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if compact:
        text = json.dumps(payload, separators=(",", ":"), sort_keys=False)
    else:
        text = json.dumps(payload, indent=2, sort_keys=False)
    path.write_text(text + "\n", encoding="utf-8")


def export_site_data(
    conn: duckdb.DuckDBPyConnection,
    output_dir: Path,
    *,
    selection: SiteRunSelection | None = None,
    bank: Bank = Bank.FED,
    doc_type: DocType = DocType.STATEMENT,
    now: Callable[[], datetime] = lambda: datetime.now(UTC),
) -> ExportReport:
    """Export manifest, timeline, sharded per-year redlines, and evidence JSON into `output_dir`."""
    runs_by_id = {r["run_id"]: r for r in _load_runs(conn)}
    sel = selection or select_latest_runs(conn)
    verify_run_consistency(runs_by_id, sel)

    doc_rows = conn.execute(
        """
        SELECT d.doc_id, CAST(d.published_at AS VARCHAR), d.published_at_precision,
               d.source_url, e.window_start, e.window_end,
               e.yield_change_2y, e.yield_change_10y
        FROM documents d
        LEFT JOIN events e ON e.doc_id = d.doc_id
        WHERE d.bank = ? AND d.doc_type = ?
        ORDER BY d.published_at, d.doc_id
        """,
        [bank.value, doc_type.value],
    ).fetchall()
    if not doc_rows:
        raise ValueError(f"no documents found for {bank.value}/{doc_type.value}")

    sent_rows = conn.execute(
        """
        SELECT s.sentence_id, s.doc_id, s.position, s.text, s.section
        FROM sentences s
        JOIN documents d ON d.doc_id = s.doc_id
        WHERE d.bank = ? AND d.doc_type = ?
        ORDER BY d.published_at, d.doc_id, s.position
        """,
        [bank.value, doc_type.value],
    ).fetchall()
    sents_by_doc: dict[str, list[Sentence]] = defaultdict(list)
    sent_text_by_id: dict[str, str] = {}
    for sid, doc_id, pos, text, section in sent_rows:
        sents_by_doc[doc_id].append(
            Sentence(sentence_id=sid, doc_id=doc_id, position=pos, text=text, section=section)
        )
        sent_text_by_id[sid] = text

    doc_score_rows = conn.execute(
        """
        SELECT doc_id, scorer, topic, score, diff_vs_previous
        FROM doc_scores
        WHERE run_id IN (?, ?)
        """,
        [sel.baseline_score_run_id, sel.llm_score_run_id],
    ).fetchall()
    overall_scores: dict[str, dict[str, float]] = defaultdict(dict)
    overall_diffs: dict[str, dict[str, float | None]] = defaultdict(dict)
    topic_scores: dict[str, dict[str, float]] = defaultdict(dict)
    for doc_id, scorer, topic, score, diff in doc_score_rows:
        if topic is None:
            overall_scores[doc_id][scorer] = round(float(score), 4)
            overall_diffs[doc_id][scorer] = None if diff is None else round(float(diff), 4)
        elif scorer == "llm":
            topic_scores[doc_id][topic] = round(float(score), 4)

    stance_rows = conn.execute(
        """
        SELECT sentence_id, scorer, topic, stance, confidence, evidence
        FROM stance_scores
        WHERE (run_id = ? AND scorer = 'llm')
           OR (run_id = ? AND scorer = 'encoder')
        """,
        [sel.llm_score_run_id, sel.baseline_score_run_id],
    ).fetchall()
    llm_by_sent: dict[str, dict[str, Any]] = {}
    enc_by_sent: dict[str, str] = {}
    topic_vals: dict[str, list[float]] = defaultdict(list)
    topic_unique: dict[str, dict[str, float]] = defaultdict(dict)
    for sid, scorer, topic, stance, _conf, evidence in stance_rows:
        if scorer == "llm":
            llm_by_sent[sid] = {
                "topic": topic,
                "stance": stance,
                "evidence": evidence,
            }
            val = 1.0 if stance == "hawkish" else (-1.0 if stance == "dovish" else 0.0)
            topic_vals[topic].append(val)
            if sid in sent_text_by_id:
                topic_unique[topic][sent_text_by_id[sid]] = val
        elif scorer == "encoder":
            enc_by_sent[sid] = stance

    timeline_items: list[dict[str, Any]] = []
    redline_index: list[dict[str, Any]] = []
    redlines_by_year: dict[int, list[dict[str, Any]]] = defaultdict(list)
    annual_buckets: dict[int, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))

    prev_doc_id: str | None = None
    prev_date: str | None = None
    prev_sentences: list[Sentence] = []

    for doc_id, pub_raw, prec, source_url, w_start, w_end, dy2, dy10 in doc_rows:
        pub_dt = datetime.fromisoformat(pub_raw)
        local_date = pub_dt.astimezone(NEW_YORK).date().isoformat()
        year = pub_dt.astimezone(NEW_YORK).year
        curr_sents = sents_by_doc.get(doc_id, [])
        scores = overall_scores.get(doc_id, {})
        diffs = overall_diffs.get(doc_id, {})
        for sc_name, sc_val in scores.items():
            annual_buckets[year][sc_name].append(sc_val)

        dy2_bps = None if dy2 is None else round(float(dy2) * 100.0, 2)
        dy10_bps = None if dy10 is None else round(float(dy10) * 100.0, 2)
        ws_iso = w_start.isoformat() if w_start else None
        we_iso = w_end.isoformat() if w_end else None

        timeline_items.append(
            {
                "doc_id": doc_id,
                "date": local_date,
                "year": year,
                "published_at": pub_raw,
                "precision": prec,
                "source_url": source_url,
                "n_sentences": len(curr_sents),
                "scores": scores,
                "diffs": diffs,
                "topics": topic_scores.get(doc_id, {}),
                "window_start": ws_iso,
                "window_end": we_iso,
                "yield_change_2y_bps": dy2_bps,
                "yield_change_10y_bps": dy10_bps,
            }
        )

        redline = diff_statements(prev_doc_id, prev_sentences, doc_id, curr_sents)
        rendered_items = []
        for item in redline.items:
            llm_info = llm_by_sent.get(item.curr_sentence_id) if item.curr_sentence_id else None
            prev_llm = llm_by_sent.get(item.prev_sentence_id) if item.prev_sentence_id else None
            enc_st = enc_by_sent.get(item.curr_sentence_id) if item.curr_sentence_id else None
            rendered_items.append(
                {
                    "kind": item.kind.value,
                    "prev_text": item.prev_text,
                    "curr_text": item.curr_text,
                    "spans": [{"op": s.op, "text": s.text} for s in item.word_spans],
                    "llm": llm_info,
                    "prev_llm": prev_llm,
                    "encoder_stance": enc_st,
                }
            )

        counts = {
            "added": redline.added,
            "removed": redline.removed,
            "modified": redline.modified,
            "unchanged": redline.unchanged,
        }
        redline_index.append(
            {
                "doc_id": doc_id,
                "date": local_date,
                "year": year,
                "scores": {"llm": scores.get("llm"), "encoder": scores.get("encoder")},
                "diffs": {"llm": diffs.get("llm")},
                "counts": counts,
            }
        )
        redlines_by_year[year].append(
            {
                "doc_id": doc_id,
                "date": local_date,
                "year": year,
                "prev_doc_id": prev_doc_id,
                "prev_date": prev_date,
                "precision": prec,
                "source_url": source_url,
                "scores": scores,
                "diffs": diffs,
                "window_start": ws_iso,
                "window_end": we_iso,
                "yield_change_2y_bps": dy2_bps,
                "yield_change_10y_bps": dy10_bps,
                "counts": counts,
                "items": rendered_items,
            }
        )

        prev_doc_id = doc_id
        prev_date = local_date
        prev_sentences = curr_sents

    annual = [
        {
            "year": yr,
            "n": max(len(vals) for vals in by_sc.values()),
            "scores": {sc: round(sum(vals) / len(vals), 4) for sc, vals in sorted(by_sc.items())},
        }
        for yr, by_sc in sorted(annual_buckets.items())
    ]

    topic_summary = sorted(
        [
            {
                "topic": topic,
                "n_sentences": len(vals),
                "n_unique": len(topic_unique[topic]),
                "mean_stance": round(sum(vals) / len(vals), 4),
                "mean_stance_unique": (
                    round(sum(topic_unique[topic].values()) / len(topic_unique[topic]), 4)
                    if topic_unique[topic]
                    else 0.0
                ),
            }
            for topic, vals in topic_vals.items()
        ],
        key=lambda x: -x["mean_stance"],
    )

    def run_meta(role: str, run_id: str | None) -> dict[str, Any] | None:
        if run_id is None or run_id not in runs_by_id:
            return None
        r = runs_by_id[run_id]
        return {
            "role": role,
            "run_id": r["run_id"],
            "git_sha": r["git_sha"],
            "config_hash": r["config_hash"],
            "started_at": r["started_at"],
        }

    manifest_runs = [
        meta
        for meta in (
            run_meta("dev_eval", sel.dev_run_id),
            run_meta("dev_calibration", sel.dev_calibration_run_id),
            run_meta("test_eval", sel.test_run_id),
            run_meta("baseline_statement_scores", sel.baseline_score_run_id),
            run_meta("llm_statement_scores", sel.llm_score_run_id),
            run_meta("event_study", sel.event_study_run_id),
            run_meta("leakage_tests", sel.leakage_run_id),
        )
        if meta is not None
    ]

    manifest = {
        "generated_at": now().isoformat(),
        "bank": bank.value,
        "doc_type": doc_type.value,
        "statement_count": len(timeline_items),
        "unique_sentences": len(set(sent_text_by_id.values())),
        "total_sentences": len(sent_text_by_id),
        "first_date": timeline_items[0]["date"],
        "last_date": timeline_items[-1]["date"],
        "run_ids": {
            "dev_eval": sel.dev_run_id,
            "dev_calibration": sel.dev_calibration_run_id,
            "test_eval": sel.test_run_id,
            "baseline_statement_scores": sel.baseline_score_run_id,
            "llm_statement_scores": sel.llm_score_run_id,
            "event_study": sel.event_study_run_id,
            "leakage_tests": sel.leakage_run_id,
        },
        "runs": manifest_runs,
    }

    timeline_payload = {
        "run_ids": {
            "llm": sel.llm_score_run_id,
            "baselines": sel.baseline_score_run_id,
        },
        "unique_sentences": len(set(sent_text_by_id.values())),
        "total_sentences": len(sent_text_by_id),
        "statements": timeline_items,
        "annual": annual,
        "topic_summary": topic_summary,
    }

    redlines_index_payload = {
        "run_ids": {
            "llm": sel.llm_score_run_id,
            "baselines": sel.baseline_score_run_id,
        },
        "statements": redline_index,
    }

    evidence_payload = {
        "dev_eval": (
            {
                "run_id": sel.dev_run_id,
                "metrics": runs_by_id[sel.dev_run_id]["metrics"],
            }
            if sel.dev_run_id and sel.dev_run_id in runs_by_id
            else None
        ),
        "test_eval": {
            "run_id": sel.test_run_id,
            "frozen_run_id": runs_by_id[sel.test_run_id]["config"].get("frozen_run_id"),
            "metrics": runs_by_id[sel.test_run_id]["metrics"],
        },
        "event_study": {
            "run_id": sel.event_study_run_id,
            "config": runs_by_id[sel.event_study_run_id]["config"],
            "metrics": runs_by_id[sel.event_study_run_id]["metrics"],
        },
        "leakage": (
            {
                "run_id": sel.leakage_run_id,
                "metrics": runs_by_id[sel.leakage_run_id]["metrics"],
            }
            if sel.leakage_run_id and sel.leakage_run_id in runs_by_id
            else None
        ),
    }

    written: list[str] = [
        "manifest.json",
        "timeline.json",
        "redlines_index.json",
        "evidence.json",
    ]
    _write_json(output_dir / "manifest.json", manifest)
    _write_json(output_dir / "timeline.json", timeline_payload, compact=True)
    _write_json(output_dir / "redlines_index.json", redlines_index_payload, compact=True)
    _write_json(output_dir / "evidence.json", evidence_payload)

    # Remove legacy monolithic redlines.json if present so no stale 2.6MB blob lingers.
    legacy = output_dir / "redlines.json"
    if legacy.exists():
        legacy.unlink()

    redlines_dir = output_dir / "redlines"
    for yr, yr_items in sorted(redlines_by_year.items()):
        rel = f"redlines/{yr}.json"
        _write_json(redlines_dir / f"{yr}.json", {"year": yr, "statements": yr_items}, compact=True)
        written.append(rel)

    return ExportReport(
        output_dir=output_dir,
        files=tuple(written),
        statements=len(timeline_items),
        runs=sel,
    )
