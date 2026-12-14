import json
from datetime import UTC, date, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import duckdb
import pytest

from cbce.site.export import export_site_data, select_latest_runs
from cbce.store.ddl import create_schema
from cbce.store.runs import canonical_json, config_hash

NY = ZoneInfo("America/New_York")
NOW = datetime(2026, 12, 14, tzinfo=UTC)


def _seed_db() -> duckdb.DuckDBPyConnection:
    conn = duckdb.connect(":memory:")
    create_schema(conn)

    def add_run(run_id: str, ts: datetime, cfg: dict, metrics: dict) -> None:
        conn.execute(
            "INSERT INTO runs VALUES (?, ?, ?, ?, ?)",
            [
                run_id,
                "a" * 40,
                config_hash(cfg),
                ts,
                canonical_json({"config": cfg, "metrics": metrics}),
            ],
        )

    add_run(
        "run-dev",
        datetime(2026, 11, 2, tzinfo=UTC),
        {"split": "s", "scorers": {"llm": {}}},
        {"scorers": {}},
    )
    add_run(
        "run-test",
        datetime(2026, 12, 13, 22, 0, tzinfo=UTC),
        {"eval_split": "test", "frozen_run_id": "run-dev", "scorers": {"llm": {}}},
        {"n_sentences": 563, "scorers": {}},
    )
    add_run(
        "run-base",
        datetime(2026, 12, 13, 23, 0, tzinfo=UTC),
        {"kind": "corpus_score", "scorers": {"encoder": {}, "finbert": {}}},
        {},
    )
    add_run(
        "run-llm",
        datetime(2026, 12, 13, 23, 30, tzinfo=UTC),
        {"kind": "corpus_score", "scorers": {"llm": {}}},
        {},
    )
    add_run(
        "run-events",
        datetime(2026, 12, 14, 0, 0, tzinfo=UTC),
        {"kind": "event_study", "score_run_ids": ["run-base", "run-llm"]},
        {"results": {}},
    )
    add_run(
        "run-leak",
        datetime(2026, 12, 14, 1, 0, tzinfo=UTC),
        {"kind": "leakage_tests"},
        {"pre_post_cutoff": {}},
    )

    for i, (doc_id, dt, text, stance, score, diff) in enumerate(
        [
            (
                "d1",
                date(2024, 1, 31),
                "Inflation has remained elevated over the past year.",
                "hawkish",
                1.0,
                None,
            ),
            (
                "d2",
                date(2024, 3, 20),
                "Inflation has eased modestly over the past year.",
                "dovish",
                -1.0,
                -2.0,
            ),
        ]
    ):
        ts = datetime(dt.year, dt.month, dt.day, 14, 0, tzinfo=NY)
        conn.execute(
            "INSERT INTO documents VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            [
                doc_id,
                "fed",
                "statement",
                ts,
                "minute",
                ts,
                f"https://fed.test/{doc_id}",
                "raw",
                NOW,
            ],
        )
        sid = f"s{i}"
        conn.execute("INSERT INTO sentences VALUES (?, ?, ?, ?, ?)", [sid, doc_id, 0, text, None])
        conn.execute(
            "INSERT INTO stance_scores VALUES (?, ?, ?, ?, ?, ?, ?)",
            [sid, "llm", "inflation", stance, 0.9, "Inflation", "run-llm"],
        )
        conn.execute(
            "INSERT INTO stance_scores VALUES (?, ?, ?, ?, ?, ?, ?)",
            [sid, "encoder", "other", stance, 0.8, None, "run-base"],
        )
        conn.execute(
            "INSERT INTO doc_scores VALUES (?, ?, ?, ?, ?, ?)",
            [doc_id, "llm", None, score, diff, "run-llm"],
        )
        conn.execute(
            "INSERT INTO doc_scores VALUES (?, ?, ?, ?, ?, ?)",
            [doc_id, "llm", "inflation", score, diff, "run-llm"],
        )
        conn.execute(
            "INSERT INTO doc_scores VALUES (?, ?, ?, ?, ?, ?)",
            [doc_id, "encoder", None, score, diff, "run-base"],
        )
        conn.execute(
            "INSERT INTO events VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            [f"fed-{doc_id}", "fed", doc_id, ts, date(2024, 1, 30), dt, 0.05, 0.02],
        )
    return conn


def test_select_latest_runs_resolves_every_stage() -> None:
    conn = _seed_db()
    sel = select_latest_runs(conn)
    assert sel.dev_run_id == "run-dev"
    assert sel.test_run_id == "run-test"
    assert sel.baseline_score_run_id == "run-base"
    assert sel.llm_score_run_id == "run-llm"
    assert sel.event_study_run_id == "run-events"
    assert sel.leakage_run_id == "run-leak"


def test_export_site_data_writes_traceable_json_bundle(tmp_path: Path) -> None:
    conn = _seed_db()
    out = tmp_path / "data"

    report = export_site_data(conn, out, now=lambda: NOW)

    assert report.statements == 2
    assert set(report.files) == {"manifest.json", "timeline.json", "redlines.json", "evidence.json"}

    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["statement_count"] == 2
    assert len(manifest["runs"]) == 6

    timeline = json.loads((out / "timeline.json").read_text())
    assert [s["date"] for s in timeline["statements"]] == ["2024-01-31", "2024-03-20"]
    assert timeline["statements"][0]["yield_change_2y_bps"] == 5.0

    redlines = json.loads((out / "redlines.json").read_text())
    assert redlines["statements"][1]["counts"]["modified"] == 1
    assert redlines["statements"][1]["items"][0]["llm"]["evidence"] == "Inflation"

    evidence = json.loads((out / "evidence.json").read_text())
    assert evidence["test_eval"]["run_id"] == "run-test"
    assert evidence["event_study"]["run_id"] == "run-events"


def test_select_latest_runs_refuses_incomplete_db() -> None:
    conn = duckdb.connect(":memory:")
    create_schema(conn)
    with pytest.raises(ValueError, match="missing recorded runs"):
        select_latest_runs(conn)
