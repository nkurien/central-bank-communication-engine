import json
import subprocess
from datetime import UTC, datetime
from pathlib import Path

import duckdb
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from cbce.eval.dev_report import build_metrics, format_table
from cbce.eval.labelled import LabelledSentence
from cbce.eval.test_report import (
    FrozenRunError,
    cached_test_encoder_predictions,
    eval_test,
    eval_test_config,
    verify_frozen_run,
)
from cbce.scoring import encoder
from cbce.scoring.majority import MajorityScorer
from cbce.store import raw
from cbce.store.ddl import create_schema
from cbce.store.runs import DirtyTreeError, canonical_json, config_hash
from cbce.store.schema import Stance

H, N, D = Stance.HAWKISH, Stance.NEUTRAL, Stance.DOVISH
CYCLE = [H, N, D]
NOW = datetime(2026, 11, 2, tzinfo=UTC)
FROZEN_LLM = {
    "model": "qwen3:4b",
    "model_version": "digest-1",
    "prompt_version": "stance_v2",
    "prompt_sha256": "abc",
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


@pytest.fixture
def labelled(tmp_path: Path) -> tuple[Path, dict[str, str]]:
    root = tmp_path / "raw"
    # Years span 1996..2007 so both dev and test (1998, 2002, 2006) have multiple years and classes.
    rows = [(i, f"sentence {i}", 1996 + (i % 12), i % 3) for i in range(72)]
    index, text, year, label = zip(*rows, strict=True)
    sink = pa.BufferOutputStream()
    pq.write_table(pa.table({"index": index, "sentence": text, "year": year, "label": label}), sink)
    digest = raw.put(root, sink.getvalue().to_pybytes())[0]
    return root, {"train": digest}


@pytest.fixture
def conn() -> duckdb.DuckDBPyConnection:
    connection = duckdb.connect(":memory:")
    create_schema(connection)
    return connection


def insert_run(conn: duckdb.DuckDBPyConnection, run_id: str, config: dict[str, object]) -> None:
    conn.execute(
        "INSERT INTO runs VALUES (?, ?, ?, ?, ?)",
        [
            run_id,
            "a" * 40,
            config_hash(config),
            NOW,
            canonical_json({"config": config, "metrics": {}}),
        ],
    )


def test_verify_frozen_run_accepts_matching_dev_run(conn: duckdb.DuckDBPyConnection) -> None:
    insert_run(conn, "run-dev-1", {"split": "years-mod4-eq2-v1", "scorers": {"llm": FROZEN_LLM}})

    stored = verify_frozen_run(conn, "run-dev-1", llm=FROZEN_LLM)

    assert stored["scorers"]["llm"] == FROZEN_LLM


def test_verify_frozen_run_refuses_missing_run(conn: duckdb.DuckDBPyConnection) -> None:
    with pytest.raises(FrozenRunError, match="not found"):
        verify_frozen_run(conn, "run-missing")


def test_verify_frozen_run_refuses_test_run_as_frozen_source(
    conn: duckdb.DuckDBPyConnection,
) -> None:
    insert_run(conn, "run-test-1", {"eval_split": "test", "scorers": {"llm": FROZEN_LLM}})

    with pytest.raises(FrozenRunError, match="not a frozen dev run"):
        verify_frozen_run(conn, "run-test-1", llm=FROZEN_LLM)


@pytest.mark.parametrize(
    ("recorded_scorers", "passed_llm", "match"),
    [
        pytest.param({}, FROZEN_LLM, "did not record an LLM", id="no_llm_recorded"),
        pytest.param(
            {"llm": FROZEN_LLM},
            {**FROZEN_LLM, "prompt_sha256": "edited"},
            "does not match",
            id="prompt_changed",
        ),
        pytest.param(
            {"llm": FROZEN_LLM},
            {**FROZEN_LLM, "model_version": "digest-2"},
            "does not match",
            id="weights_changed",
        ),
    ],
)
def test_verify_frozen_run_refuses_mismatched_llm(
    conn: duckdb.DuckDBPyConnection,
    recorded_scorers: dict[str, object],
    passed_llm: dict[str, object],
    match: str,
) -> None:
    insert_run(conn, "run-dev-1", {"scorers": recorded_scorers})

    with pytest.raises(FrozenRunError, match=match):
        verify_frozen_run(conn, "run-dev-1", llm=passed_llm)


def test_eval_test_scores_only_test_years_and_records_traceable_run(
    repo: Path, labelled, conn: duckdb.DuckDBPyConnection
) -> None:
    root, files = labelled
    insert_run(conn, "run-dev-1", {"scorers": {"llm": FROZEN_LLM}})
    seen_years: dict[str, set[int]] = {}

    def predict(dev, test, run_id):
        seen_years["dev"] = {s.year for s in dev}
        seen_years["test"] = {s.year for s in test}
        return {"perfect": [s.stance for s in test], "neutral": [N] * len(test)}

    cfg = eval_test_config("run-dev-1", include_encoder=False, llm=FROZEN_LLM)
    metrics, run = eval_test(conn, repo, root, "run-dev-1", predict, cfg, labelled_files=files)

    assert seen_years["test"] == {1998, 2002, 2006}
    assert seen_years["dev"].isdisjoint(seen_years["test"])
    assert metrics["n_sentences"] == 18
    assert metrics["n_year_clusters"] == 3
    assert metrics["scorers"]["perfect"]["macro_f1"] == 1.0
    stored = json.loads(
        conn.execute("SELECT metrics_json FROM runs WHERE run_id = ?", [run.run_id]).fetchone()[0]
    )
    assert stored["config"]["eval_split"] == "test"
    assert stored["config"]["frozen_run_id"] == "run-dev-1"


def test_eval_test_refuses_dirty_tree_before_scoring(
    repo: Path, labelled, conn: duckdb.DuckDBPyConnection
) -> None:
    root, files = labelled
    insert_run(conn, "run-dev-1", {"scorers": {}})
    (repo / "code.py").write_text("x = 2\n")
    called = False

    def predict(dev, test, run_id):
        nonlocal called
        called = True
        return {}

    with pytest.raises(DirtyTreeError, match="uncommitted"):
        eval_test(conn, repo, root, "run-dev-1", predict, {}, labelled_files=files)
    assert called is False


def test_eval_test_refuses_unverified_frozen_run_before_scoring(
    repo: Path, labelled, conn: duckdb.DuckDBPyConnection
) -> None:
    root, files = labelled
    called = False

    def predict(dev, test, run_id):
        nonlocal called
        called = True
        return {}

    with pytest.raises(FrozenRunError):
        eval_test(conn, repo, root, "run-does-not-exist", predict, {}, labelled_files=files)
    assert called is False


def test_eval_test_catches_tree_dirtied_during_run(
    repo: Path, labelled, conn: duckdb.DuckDBPyConnection
) -> None:
    root, files = labelled
    insert_run(conn, "run-dev-1", {"scorers": {}})

    def predict(dev, test, run_id):
        (repo / "code.py").write_text("x = 3\n")
        return {"perfect": [s.stance for s in test]}

    with pytest.raises(DirtyTreeError, match="uncommitted"):
        eval_test(conn, repo, root, "run-dev-1", predict, {}, labelled_files=files)
    assert conn.execute("SELECT count(*) FROM runs").fetchone()[0] == 1  # only the dev run


def test_cached_test_encoder_trains_on_dev_only_and_reuses_cache(tmp_path: Path) -> None:
    dev = [LabelledSentence(f"d{i}", f"dev {i}", 1996 + i % 4, CYCLE[i % 3]) for i in range(12)]
    test = [LabelledSentence(f"t{i}", f"test {i}", 1998, CYCLE[i % 3]) for i in range(6)]
    trained_on: list[list[str]] = []

    def fake_fit(train):
        trained_on.append([s.sentence_id for s in train])
        return MajorityScorer.fit(s.stance for s in train)

    first, first_cached = cached_test_encoder_predictions(dev, test, tmp_path, "r1", fit=fake_fit)
    second, second_cached = cached_test_encoder_predictions(dev, test, tmp_path, "r2", fit=fake_fit)

    assert (first_cached, second_cached) == (False, True)
    assert first == second and len(first) == len(test)
    assert trained_on == [[s.sentence_id for s in dev]]  # never saw test


def test_cached_test_encoder_retrains_when_config_changes(tmp_path: Path) -> None:
    dev = [LabelledSentence(f"d{i}", f"dev {i}", 1996, CYCLE[i % 3]) for i in range(9)]
    test = [LabelledSentence(f"t{i}", f"test {i}", 1998, CYCLE[i % 3]) for i in range(3)]
    calls = 0

    def fake_fit(train):
        nonlocal calls
        calls += 1
        return MajorityScorer.fit(s.stance for s in train)

    cached_test_encoder_predictions(dev, test, tmp_path, "r1", fit=fake_fit)
    _, from_cache = cached_test_encoder_predictions(
        dev, test, tmp_path, "r2", config=encoder.TrainConfig(epochs=2), fit=fake_fit
    )

    assert from_cache is False and calls == 2


def test_format_table_supports_test_split_label() -> None:
    truth = [H, N, D, H, N, D]
    years = [1998, 1998, 1998, 2002, 2002, 2002]
    metrics = build_metrics(truth, years, {"a": truth, "b": [N] * 6}, n_resamples=50)

    table = format_table(metrics, split="test")

    assert table.startswith("test n=6, 2 year-clusters")
