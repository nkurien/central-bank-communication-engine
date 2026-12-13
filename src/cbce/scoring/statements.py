"""Score ingested central bank documents and aggregate document-level stance series.

Runs every selected scorer through the shared `Scorer` interface (hard rule 6), computes
point-in-time document scores and release-to-release diffs by code (hard rule 2), and writes
`runs`, `stance_scores` and `doc_scores` atomically against a clean git commit (hard rule 8).
"""

import hashlib
import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import duckdb

from cbce.diff.aggregate import aggregate_documents
from cbce.eval.dev_report import HAND_LIST
from cbce.eval.labelled import LABELLED_FILES, LabelledSentence, load_labelled
from cbce.eval.splits import SPLIT_NAME
from cbce.eval.test_report import verify_frozen_run
from cbce.scoring import encoder
from cbce.scoring.base import ScoreInput, Scorer
from cbce.scoring.dictionary import LM_MASTER_DICTIONARY_SHA256, LMToneScorer, WordListScorer
from cbce.scoring.finbert import FINBERT_MODEL, FINBERT_REVISION, FinBertScorer
from cbce.scoring.llm import LLMScorer
from cbce.store.runs import DirtyTreeError, canonical_json, git_state, new_run_id, record_run
from cbce.store.schema import Bank, DocScore, DocType, Run, Stance, StanceScore, Topic


@dataclass(frozen=True)
class ScoreSummary:
    run_id: str
    documents: int
    sentences: int
    scorers: tuple[str, ...]
    stance_rows: int
    doc_rows: int
    excluded: dict[str, list[str]]


def _fingerprint_labelled(rows: Sequence[LabelledSentence]) -> str:
    return hashlib.sha256(
        canonical_json([[s.sentence_id, s.text, s.stance.value] for s in rows]).encode()
    ).hexdigest()


def _fingerprint_inputs(items: Sequence[ScoreInput]) -> str:
    return hashlib.sha256(
        canonical_json([[i.sentence_id, i.text] for i in items]).encode()
    ).hexdigest()


class CachedCorpusEncoderScorer:
    """DistilRoBERTa trained once on dev, predicting on corpus sentences, cached on disk."""

    name = "encoder"

    def __init__(
        self,
        dev: Sequence[LabelledSentence],
        cache_dir: Path,
        *,
        config: encoder.TrainConfig | None = None,
        fit: Callable[[Sequence[LabelledSentence]], Scorer] | None = None,
    ) -> None:
        self._dev = list(dev)
        self._cache_dir = cache_dir
        self._config = config or encoder.TrainConfig()
        self._fit = fit

    def score(self, items: Sequence[ScoreInput], run_id: str) -> list[StanceScore]:
        if not items:
            return []
        key = hashlib.sha256(
            canonical_json(
                {
                    "base": encoder.BASE_MODEL,
                    "revision": encoder.BASE_REVISION,
                    "train": asdict(self._config),
                    "split": SPLIT_NAME,
                    "dev": _fingerprint_labelled(self._dev),
                    "items": _fingerprint_inputs(items),
                }
            ).encode()
        ).hexdigest()[:16]
        path = self._cache_dir / f"encoder_corpus_{key}.json"
        if path.exists():
            cached = json.loads(path.read_text())
            return [
                StanceScore(
                    sentence_id=item.sentence_id,
                    scorer=self.name,
                    topic=Topic.OTHER,
                    stance=Stance(cached[item.sentence_id]["stance"]),
                    confidence=cached[item.sentence_id]["confidence"],
                    run_id=run_id,
                )
                for item in items
            ]

        def default_fit(train: Sequence[LabelledSentence]) -> Scorer:
            return encoder.fit([s.text for s in train], [s.stance for s in train], self._config)

        fitted = (self._fit or default_fit)(self._dev)
        scores = fitted.score(items, run_id)
        self._cache_dir.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(
                {
                    s.sentence_id: {"stance": s.stance.value, "confidence": s.confidence}
                    for s in scores
                }
            )
        )
        return scores


def load_corpus(
    conn: duckdb.DuckDBPyConnection, bank: Bank, doc_type: DocType
) -> tuple[list[str], list[ScoreInput], dict[str, str]]:
    """Chronological doc_ids, ordered sentence inputs, and sentence_id -> doc_id mapping."""
    doc_rows = conn.execute(
        """
        SELECT doc_id
        FROM documents
        WHERE bank = ? AND doc_type = ?
        ORDER BY published_at, doc_id
        """,
        [bank.value, doc_type.value],
    ).fetchall()
    doc_ids = [r[0] for r in doc_rows]
    if not doc_ids:
        return [], [], {}

    sent_rows = conn.execute(
        """
        SELECT s.sentence_id, s.doc_id, s.text
        FROM sentences s
        JOIN documents d ON d.doc_id = s.doc_id
        WHERE d.bank = ? AND d.doc_type = ?
        ORDER BY d.published_at, d.doc_id, s.position
        """,
        [bank.value, doc_type.value],
    ).fetchall()
    items = [ScoreInput(sentence_id=r[0], text=r[2]) for r in sent_rows]
    sentence_to_doc = {r[0]: r[1] for r in sent_rows}
    return doc_ids, items, sentence_to_doc


def score_run_config(
    bank: Bank,
    doc_type: DocType,
    *,
    include_baselines: bool = True,
    include_encoder: bool = True,
    llm: Mapping[str, Any] | None = None,
    frozen_run_id: str | None = None,
) -> dict[str, Any]:
    """Full configuration for a corpus scoring run."""
    scorers: dict[str, Any] = {}
    if include_baselines:
        scorers["lm_tone"] = {"dictionary_sha256": LM_MASTER_DICTIONARY_SHA256}
        scorers["hand_list_v1"] = {
            "file_sha256": hashlib.sha256(HAND_LIST.read_bytes()).hexdigest()
        }
        scorers["finbert"] = {"model": FINBERT_MODEL, "revision": FINBERT_REVISION}
    if include_encoder:
        scorers["encoder"] = {
            "base": encoder.BASE_MODEL,
            "revision": encoder.BASE_REVISION,
            "train": asdict(encoder.TrainConfig()),
            "train_split": f"{SPLIT_NAME}:dev",
            "labelled_files": LABELLED_FILES,
        }
    if llm is not None:
        scorers["llm"] = dict(llm)
    config: dict[str, Any] = {
        "kind": "corpus_score",
        "bank": bank.value,
        "doc_type": doc_type.value,
        "doc_score_formula": "unweighted_net_share",
        "scorers": scorers,
    }
    if frozen_run_id is not None:
        config["frozen_run_id"] = frozen_run_id
    return config


def build_real_scorers(
    raw_root: Path,
    cache_dir: Path,
    *,
    include_baselines: bool = True,
    include_encoder: bool = True,
    llm: LLMScorer | None = None,
) -> list[Scorer]:
    """Instantiate real scorers for corpus scoring."""
    scorers: list[Scorer] = []
    if include_baselines:
        scorers.extend(
            [
                LMToneScorer.from_raw(raw_root),
                WordListScorer.from_file(HAND_LIST, "hand_list_v1"),
                FinBertScorer.load(),
            ]
        )
    if include_encoder:
        dev = load_labelled(raw_root, "dev")
        scorers.append(CachedCorpusEncoderScorer(dev, cache_dir))
    if llm is not None:
        scorers.append(llm)
    return scorers


def _insert_stance_scores(conn: duckdb.DuckDBPyConnection, rows: Sequence[StanceScore]) -> None:
    conn.executemany(
        "INSERT INTO stance_scores VALUES (?, ?, ?, ?, ?, ?, ?)",
        [
            [
                r.sentence_id,
                r.scorer,
                r.topic.value,
                r.stance.value,
                r.confidence,
                r.evidence,
                r.run_id,
            ]
            for r in rows
        ],
    )


def _insert_doc_scores(conn: duckdb.DuckDBPyConnection, rows: Sequence[DocScore]) -> None:
    conn.executemany(
        "INSERT INTO doc_scores VALUES (?, ?, ?, ?, ?, ?)",
        [
            [
                r.doc_id,
                r.scorer,
                None if r.topic is None else r.topic.value,
                r.score,
                r.diff_vs_previous,
                r.run_id,
            ]
            for r in rows
        ],
    )


def score_corpus(
    conn: duckdb.DuckDBPyConnection,
    repo: Path,
    bank: Bank,
    doc_type: DocType,
    scorers: Sequence[Scorer],
    config: Mapping[str, Any],
    *,
    frozen_run_id: str | None = None,
    record: bool = True,
    now: Callable[[], datetime] = lambda: datetime.now(UTC),
) -> tuple[ScoreSummary, Run | None]:
    """Score every sentence for (bank, doc_type), aggregate to documents, and persist atomically."""
    if not scorers:
        raise ValueError("at least one scorer is required")

    started_at = now()
    state = git_state(repo)
    if record and state.dirty:
        raise DirtyTreeError("uncommitted changes: commit them first, or pass --no-record")

    llm_cfg = config.get("scorers", {}).get("llm")
    if llm_cfg is not None:
        if not frozen_run_id:
            raise ValueError("scoring with an LLM requires --frozen-run to verify the prompt")
        verify_frozen_run(conn, frozen_run_id, llm=llm_cfg)

    doc_ids, items, sentence_to_doc = load_corpus(conn, bank, doc_type)
    if not items:
        raise ValueError(f"no sentences found for {bank.value}/{doc_type.value}")

    run_id = new_run_id(state.sha, started_at)
    all_stance_scores: list[StanceScore] = []
    all_doc_scores: list[DocScore] = []
    excluded: dict[str, list[str]] = {}
    per_scorer_stats: dict[str, dict[str, Any]] = {}

    for scorer in scorers:
        scores = scorer.score(items, run_id)
        doc_scores = aggregate_documents(
            doc_ids,
            sentence_to_doc,
            scores,
            include_topics=isinstance(scorer, LLMScorer),
        )
        all_stance_scores.extend(scores)
        all_doc_scores.extend(doc_scores)

        scorer_excluded = list(scorer.excluded) if isinstance(scorer, LLMScorer) else []
        if scorer_excluded:
            excluded[scorer.name] = scorer_excluded

        overall_docs = [d for d in doc_scores if d.topic is None]
        per_scorer_stats[scorer.name] = {
            "scored_sentences": len(scores),
            "excluded_sentences": len(scorer_excluded),
            "scored_documents": len(overall_docs),
            "mean_doc_score": (
                sum(d.score for d in overall_docs) / len(overall_docs) if overall_docs else 0.0
            ),
        }

    metrics = {
        "bank": bank.value,
        "doc_type": doc_type.value,
        "documents": len(doc_ids),
        "sentences": len(items),
        "scorers": per_scorer_stats,
        "excluded": excluded,
    }

    run: Run | None = None
    if record:
        conn.execute("BEGIN TRANSACTION")
        try:
            run = record_run(conn, repo, run_id, config, metrics, started_at, state.sha)
            _insert_stance_scores(conn, all_stance_scores)
            _insert_doc_scores(conn, all_doc_scores)
            conn.execute("COMMIT")
        except Exception:
            conn.execute("ROLLBACK")
            raise

    summary = ScoreSummary(
        run_id=run_id,
        documents=len(doc_ids),
        sentences=len(items),
        scorers=tuple(s.name for s in scorers),
        stance_rows=len(all_stance_scores),
        doc_rows=len(all_doc_scores),
        excluded=excluded,
    )
    return summary, run
