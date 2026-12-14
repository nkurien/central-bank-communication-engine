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
LLM_CFG = {
    "model": "qwen3:4b",
    "model_version": "digest-1",
    "prompt_version": "stance_v2",
    "prompt_sha256": "hash-v2",
}


def _seed_db(*, llm_score_cfg: dict | None = None, extra_test_run: bool = False):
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
        {"split": "s", "scorers": {"llm": LLM_CFG}},
        {"scorers": {}},
    )
    add_run(
        "run-test",
        datetime(2026, 12, 13, 22, 0, tzinfo=UTC),
        {"eval_split": "test", "frozen_run_id": "run-dev", "scorers": {"llm": LLM_CFG}},
        {"n_sentences": 563, "scorers": {}},
    )
    if extra_test_run:
        add_run(
            "run-test-2",
            datetime(2026, 12, 13, 22, 30, tzinfo=UTC),
            {"eval_split": "test", "frozen_run_id": "run-dev", "scorers": {"llm": LLM_CFG}},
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
        {"kind": "corpus_score", "scorers": {"llm": llm_score_cfg or LLM_CFG}},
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
        {"kind": "leakage_tests", "llm_score_run_id": "run-llm"},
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


def test_select_latest_runs_refuses_second_test_run() -> None:
    conn = _seed_db(extra_test_run=True)
    with pytest.raises(ValueError, match="single held-out test run"):
        select_latest_runs(conn)


def test_select_latest_runs_refuses_mismatched_prompt_hash() -> None:
    conn = _seed_db(llm_score_cfg={**LLM_CFG, "prompt_sha256": "different-prompt"})
    with pytest.raises(ValueError, match="prompt_sha256"):
        select_latest_runs(conn)


def test_select_latest_runs_fails_closed_on_missing_llm_or_event_lineage() -> None:
    conn = _seed_db(llm_score_cfg={"model": "qwen3:4b"})  # missing prompt_sha256, etc.
    with pytest.raises(ValueError, match="missing required LLM config field"):
        select_latest_runs(conn)

    conn2 = _seed_db()
    conn2.execute(
        "UPDATE runs SET metrics_json = ? WHERE run_id = 'run-events'",
        [canonical_json({"config": {"kind": "event_study"}, "metrics": {}})],
    )
    with pytest.raises(ValueError, match="do not match exported score runs"):
        select_latest_runs(conn2)


def test_export_site_data_writes_sharded_redlines_and_unique_topic_counts(tmp_path: Path) -> None:
    conn = _seed_db()
    out = tmp_path / "data"

    report = export_site_data(conn, out, now=lambda: NOW)

    assert report.statements == 2
    assert set(report.files) == {
        "manifest.json",
        "timeline.json",
        "redlines_index.json",
        "evidence.json",
        "redlines/2024.json",
    }

    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["statement_count"] == 2
    assert len(manifest["runs"]) == 6

    timeline = json.loads((out / "timeline.json").read_text())
    assert [s["date"] for s in timeline["statements"]] == ["2024-01-31", "2024-03-20"]
    assert timeline["statements"][0]["yield_change_2y_bps"] == 5.0
    assert timeline["topic_summary"][0]["n_unique"] == 2

    idx = json.loads((out / "redlines_index.json").read_text())
    assert len(idx["statements"]) == 2
    yr2024 = json.loads((out / "redlines/2024.json").read_text())
    assert yr2024["statements"][1]["counts"]["modified"] == 1
    assert yr2024["statements"][1]["window_start"] == "2024-01-30"
    assert yr2024["statements"][1]["window_end"] == "2024-03-20"
    assert yr2024["statements"][1]["items"][0]["llm"]["evidence"] == "Inflation"
    assert "confidence" not in yr2024["statements"][1]["items"][0]["llm"]

    evidence = json.loads((out / "evidence.json").read_text())
    assert evidence["test_eval"]["run_id"] == "run-test"
    assert evidence["event_study"]["run_id"] == "run-events"


def test_exported_bundle_never_redistributes_synthetic_labelled_sentences(tmp_path: Path) -> None:
    """Offline licence guard: synthetic labelled sentences never leak into an exported bundle."""
    conn = _seed_db()
    out = tmp_path / "data"
    export_site_data(conn, out, now=lambda: NOW)

    forbidden = [
        "Some participants noted that inflation expectations had drifted noticeably.",
        "Several members judged that a faster pace of tightening might become appropriate.",
    ]
    all_exported = "\n".join(p.read_text() for p in out.rglob("*.json"))
    for sentence in forbidden:
        assert sentence not in all_exported


def test_live_site_export_never_redistributes_tdw_sentences() -> None:
    """Licence guard (CC BY-NC 4.0) against the real site export, DuckDB, and raw TDW files."""
    repo_root = Path(__file__).parent.parent
    raw_root = repo_root / "data" / "raw"
    site_data = repo_root / "site" / "data"
    db_path = repo_root / "data" / "processed" / "cbce.duckdb"
    if not (raw_root.exists() and db_path.exists() and (site_data / "manifest.json").exists()):
        pytest.skip("local data/raw, cbce.duckdb, or site/data not present")

    from cbce.eval.labelled import LABELLED_FILES, load_labelled
    from cbce.store import raw

    if not all(raw.raw_path(raw_root, d).exists() for d in LABELLED_FILES.values()):
        pytest.skip("local Trillion Dollar Words parquet files not present in data/raw")

    manifest = json.loads((site_data / "manifest.json").read_text())
    test_run_id = manifest["run_ids"]["test_eval"]
    ro = duckdb.connect(str(db_path), read_only=True)
    test_row = ro.execute(
        "SELECT metrics_json FROM runs WHERE run_id = ?", [test_run_id]
    ).fetchone()
    assert test_row is not None
    frozen_run_id = json.loads(test_row[0])["config"]["frozen_run_id"]
    assert frozen_run_id

    dev_rows = load_labelled(raw_root, "dev")
    test_rows = load_labelled(raw_root, "test", frozen_run_id=frozen_run_id)
    all_tdw = {s.text for s in (*dev_rows, *test_rows) if len(s.text) >= 30}

    # 1. Non-redline JSON files must contain ZERO TDW sentences at all.
    for name in ("manifest.json", "evidence.json", "timeline.json", "redlines_index.json"):
        blob = (site_data / name).read_text()
        for text in all_tdw:
            assert text not in blob, f"labelled sentence leaked into {name}"

    # 2. Every text field in every redline shard must come verbatim from public Fed
    # statement sentences in `documents`, never from TDW.
    stmt_texts = {
        r[0]
        for r in ro.execute(
            """
            SELECT DISTINCT s.text FROM sentences s
            JOIN documents d ON d.doc_id = s.doc_id
            WHERE d.bank = 'fed' AND d.doc_type = 'statement'
            """
        ).fetchall()
    }
    shards = sorted((site_data / "redlines").glob("*.json"))
    assert shards
    for path in shards:
        data = json.loads(path.read_text())
        for stmt in data["statements"]:
            for item in stmt["items"]:
                if item["curr_text"] is not None:
                    assert item["curr_text"] in stmt_texts
                if item["prev_text"] is not None:
                    assert item["prev_text"] in stmt_texts


def test_select_latest_runs_resolves_dev_calibration_run() -> None:
    # Arrange
    conn = _seed_db()
    cfg = {"split": "s", "scorers": {"llm": LLM_CFG}}
    metrics = {"scorers": {"llm": {"calibration": {"ece": 0.28, "populated_bins": 2}}}}
    conn.execute(
        "INSERT INTO runs VALUES (?, ?, ?, ?, ?)",
        [
            "run-dev-cal",
            "b" * 40,
            config_hash(cfg),
            datetime(2026, 12, 14, 2, 0, tzinfo=UTC),
            canonical_json({"config": cfg, "metrics": metrics}),
        ],
    )

    # Act
    sel = select_latest_runs(conn)

    # Assert
    assert sel.dev_run_id == "run-dev"
    assert sel.dev_calibration_run_id == "run-dev-cal"


def test_select_latest_runs_refuses_incomplete_db() -> None:
    conn = duckdb.connect(":memory:")
    create_schema(conn)
    with pytest.raises(ValueError, match="missing recorded runs"):
        select_latest_runs(conn)
