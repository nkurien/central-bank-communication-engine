import json
import subprocess
from datetime import UTC, datetime
from pathlib import Path

import duckdb
import pytest

from cbce.eval.labelled import LabelledSentence
from cbce.eval.test_report import FrozenRunError
from cbce.scoring.base import ScoreInput
from cbce.scoring.llm import CallCache, LLMScorer, Prompt
from cbce.scoring.llm_client import LLMResponse
from cbce.scoring.majority import MajorityScorer
from cbce.scoring.statements import (
    CachedCorpusEncoderScorer,
    load_corpus,
    score_corpus,
)
from cbce.store.ddl import create_schema
from cbce.store.runs import DirtyTreeError, canonical_json, config_hash
from cbce.store.schema import Bank, DocType, Stance, StanceScore, Topic

NOW = datetime(2026, 12, 13, tzinfo=UTC)
PROMPT = Prompt(version="stance_v2", system="sys", user_template="Sentence: {sentence}")
FROZEN_LLM = {
    "model": "qwen3:4b",
    "model_version": "digest-1",
    "prompt_version": "stance_v2",
    "prompt_sha256": PROMPT.sha256,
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
def db() -> duckdb.DuckDBPyConnection:
    conn = duckdb.connect(":memory:")
    create_schema(conn)
    # Two statements (inserted out of chronological order to test ORDER BY) and one other_release.
    docs = [
        (
            "d2",
            "fed",
            "statement",
            datetime(2024, 3, 20, 18, 0, tzinfo=UTC),
            "minute",
            datetime(2024, 3, 20, 18, 0, tzinfo=UTC),
            "https://example.test/d2",
            "data/raw/d2",
            NOW,
        ),
        (
            "d1",
            "fed",
            "statement",
            datetime(2024, 1, 31, 19, 0, tzinfo=UTC),
            "minute",
            datetime(2024, 1, 31, 19, 0, tzinfo=UTC),
            "https://example.test/d1",
            "data/raw/d1",
            NOW,
        ),
        (
            "o1",
            "fed",
            "other_release",
            datetime(2024, 2, 15, 19, 0, tzinfo=UTC),
            "minute",
            datetime(2024, 2, 15, 19, 0, tzinfo=UTC),
            "https://example.test/o1",
            "data/raw/o1",
            NOW,
        ),
    ]
    conn.executemany("INSERT INTO documents VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)", docs)
    sents = [
        ("s1a", "d1", 0, "Inflation is too high.", None),
        ("s1b", "d1", 1, "Activity is steady.", None),
        ("s2a", "d2", 0, "Inflation has eased.", None),
        ("s2b", "d2", 1, "Unemployment is rising.", None),
        ("so1", "o1", 0, "Facility notice.", None),
    ]
    conn.executemany("INSERT INTO sentences VALUES (?, ?, ?, ?, ?)", sents)
    return conn


class StubScorer:
    def __init__(self, name: str, mapping: dict[str, Stance]) -> None:
        self.name = name
        self._mapping = mapping

    def score(self, items, run_id: str) -> list[StanceScore]:
        return [
            StanceScore(
                sentence_id=item.sentence_id,
                scorer=self.name,
                topic=Topic.OTHER,
                stance=self._mapping[item.sentence_id],
                confidence=1.0,
                run_id=run_id,
            )
            for item in items
        ]


def test_load_corpus_filters_doc_type_and_orders_chronologically(
    db: duckdb.DuckDBPyConnection,
) -> None:
    doc_ids, items, sent_to_doc = load_corpus(db, Bank.FED, DocType.STATEMENT)

    assert doc_ids == ["d1", "d2"]
    assert [i.sentence_id for i in items] == ["s1a", "s1b", "s2a", "s2b"]
    assert sent_to_doc == {"s1a": "d1", "s1b": "d1", "s2a": "d2", "s2b": "d2"}


def test_score_corpus_persists_run_stance_and_doc_scores_atomically(
    db: duckdb.DuckDBPyConnection, repo: Path
) -> None:
    scorer = StubScorer(
        "stub",
        {
            "s1a": Stance.HAWKISH,
            "s1b": Stance.NEUTRAL,
            "s2a": Stance.DOVISH,
            "s2b": Stance.DOVISH,
        },
    )

    summary, run = score_corpus(
        db,
        repo,
        Bank.FED,
        DocType.STATEMENT,
        [scorer],
        {"kind": "corpus_score", "scorers": {"stub": {}}},
    )

    assert run is not None
    assert (summary.documents, summary.sentences, summary.stance_rows, summary.doc_rows) == (
        2,
        4,
        4,
        2,
    )
    doc_rows = db.execute(
        """
        SELECT ds.doc_id, ds.score, ds.diff_vs_previous
        FROM doc_scores ds
        JOIN documents d ON d.doc_id = ds.doc_id
        ORDER BY d.published_at
        """
    ).fetchall()
    assert doc_rows == [
        ("d1", pytest.approx(0.5), None),
        ("d2", pytest.approx(-1.0), pytest.approx(-1.5)),
    ]


def test_score_corpus_refuses_dirty_tree_and_writes_nothing(
    db: duckdb.DuckDBPyConnection, repo: Path
) -> None:
    (repo / "code.py").write_text("x = 2\n")
    scorer = StubScorer("stub", {})

    with pytest.raises(DirtyTreeError, match="--no-record"):
        score_corpus(db, repo, Bank.FED, DocType.STATEMENT, [scorer], {})

    assert db.execute("SELECT count(*) FROM runs").fetchone()[0] == 0
    assert db.execute("SELECT count(*) FROM stance_scores").fetchone()[0] == 0


def test_score_corpus_with_llm_verifies_frozen_run_and_records_topics_and_exclusions(
    db: duckdb.DuckDBPyConnection, repo: Path
) -> None:
    # Seed a matching frozen dev run.
    dev_cfg = {"split": "years-mod4-eq2-v1", "scorers": {"llm": FROZEN_LLM}}
    db.execute(
        "INSERT INTO runs VALUES (?, ?, ?, ?, ?)",
        [
            "run-dev-frozen",
            "a" * 40,
            config_hash(dev_cfg),
            NOW,
            canonical_json({"config": dev_cfg, "metrics": {}}),
        ],
    )

    class FakeClient:
        model = "qwen3:4b"
        model_version = "digest-1"

        def __init__(self) -> None:
            self._replies = [
                json.dumps(
                    {
                        "topic": "inflation",
                        "stance": "hawkish",
                        "confidence": 0.9,
                        "evidence": "too high",
                    }
                ),
                "bad json",
                "still bad",  # s1b excluded after 2 attempts
                json.dumps(
                    {
                        "topic": "inflation",
                        "stance": "dovish",
                        "confidence": 0.8,
                        "evidence": "eased",
                    }
                ),
                json.dumps(
                    {
                        "topic": "labour",
                        "stance": "dovish",
                        "confidence": 0.8,
                        "evidence": "rising",
                    }
                ),
            ]

        def complete(self, system, user, schema):
            return LLMResponse(text=self._replies.pop(0), tokens=10)

    llm_scorer = LLMScorer(FakeClient(), PROMPT, CallCache(db), clock=lambda: NOW)
    summary, run = score_corpus(
        db,
        repo,
        Bank.FED,
        DocType.STATEMENT,
        [llm_scorer],
        {"kind": "corpus_score", "scorers": {"llm": FROZEN_LLM}},
        frozen_run_id="run-dev-frozen",
    )

    assert run is not None
    assert summary.excluded == {"llm": ["s1b"]}
    assert summary.stance_rows == 3  # 4 sentences minus 1 excluded
    # d1: overall + inflation (2); d2: overall + inflation + labour (3) => 5 doc_score rows
    assert summary.doc_rows == 5


def test_score_corpus_with_llm_refuses_unverified_frozen_run(
    db: duckdb.DuckDBPyConnection, repo: Path
) -> None:
    scorer = StubScorer("llm", {})
    with pytest.raises(FrozenRunError):
        score_corpus(
            db,
            repo,
            Bank.FED,
            DocType.STATEMENT,
            [scorer],
            {"scorers": {"llm": FROZEN_LLM}},
            frozen_run_id="run-missing",
        )


def test_cached_corpus_encoder_trains_once_and_reuses_cache(tmp_path: Path) -> None:
    dev = [LabelledSentence(f"d{i}", f"dev {i}", 2000, Stance.HAWKISH) for i in range(6)]
    items = [ScoreInput("s1", "Inflation rose."), ScoreInput("s2", "Growth slowed.")]
    calls = 0

    def fake_fit(train):
        nonlocal calls
        calls += 1
        return MajorityScorer.fit(s.stance for s in train)

    scorer = CachedCorpusEncoderScorer(dev, tmp_path, fit=fake_fit)
    first = scorer.score(items, "run-1")
    second = scorer.score(items, "run-2")

    assert calls == 1
    assert [s.stance for s in first] == [s.stance for s in second]
    assert [s.run_id for s in second] == ["run-2", "run-2"]
