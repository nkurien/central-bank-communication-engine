"""Held-out test-split evaluation: run once after a prompt version is frozen (hard rule 3).

Refuses unless the git tree is clean and `frozen_run_id` refers to a recorded dev run whose
LLM configuration matches what is being evaluated. Supervised baselines (majority, encoder)
are fitted on dev only and evaluated on test.
"""

import hashlib
import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import duckdb

from cbce.eval.bootstrap import BOOTSTRAP_SEED
from cbce.eval.dev_report import (
    HAND_LIST,
    N_RESAMPLES,
    ExcludedSentencesError,
    build_metrics,
)
from cbce.eval.labelled import LABELLED_FILES, LabelledSentence, load_labelled
from cbce.eval.splits import SPLIT_NAME
from cbce.scoring import encoder
from cbce.scoring.base import ScoreInput
from cbce.scoring.dictionary import LM_MASTER_DICTIONARY_SHA256, LMToneScorer, WordListScorer
from cbce.scoring.finbert import FINBERT_MODEL, FINBERT_REVISION, FinBertScorer
from cbce.scoring.llm import LLMScorer
from cbce.scoring.majority import MajorityScorer
from cbce.store.runs import DirtyTreeError, canonical_json, git_state, new_run_id, record_run
from cbce.store.schema import Run, Stance

TestPredict = Callable[
    [Sequence[LabelledSentence], Sequence[LabelledSentence], str], dict[str, list[Stance]]
]


class FrozenRunError(ValueError):
    """The named frozen run is missing, not a dev run, or does not match the model/prompt."""


def verify_frozen_run(
    conn: duckdb.DuckDBPyConnection,
    frozen_run_id: str,
    *,
    llm: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Verify `frozen_run_id` exists in `runs`, is a dev run, and matches `llm` if provided."""
    row = conn.execute("SELECT metrics_json FROM runs WHERE run_id = ?", [frozen_run_id]).fetchone()
    if row is None:
        raise FrozenRunError(f"frozen run {frozen_run_id!r} was not found in runs")
    stored_config = json.loads(row[0]).get("config", {})
    if stored_config.get("eval_split") == "test":
        raise FrozenRunError(f"{frozen_run_id!r} is a test run, not a frozen dev run")
    if llm is not None:
        recorded_llm = stored_config.get("scorers", {}).get("llm")
        if recorded_llm is None:
            raise FrozenRunError(f"{frozen_run_id!r} did not record an LLM configuration")
        if dict(llm) != recorded_llm:
            raise FrozenRunError(
                f"LLM config does not match frozen run {frozen_run_id!r}: "
                f"got {dict(llm)!r}, frozen has {recorded_llm!r}"
            )
    return stored_config


def eval_test_config(
    frozen_run_id: str,
    *,
    include_encoder: bool = True,
    llm: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Everything that determines the held-out test table."""
    config: dict[str, Any] = {
        "eval_split": "test",
        "frozen_run_id": frozen_run_id,
        "split": SPLIT_NAME,
        "labelled_files": LABELLED_FILES,
        "bootstrap": {"seed": BOOTSTRAP_SEED, "n_resamples": N_RESAMPLES, "level": 0.95},
        "scorers": {
            "majority": "most common dev label",
            "lm_tone": {"dictionary_sha256": LM_MASTER_DICTIONARY_SHA256},
            "hand_list_v1": {"file_sha256": hashlib.sha256(HAND_LIST.read_bytes()).hexdigest()},
            "finbert": {"model": FINBERT_MODEL, "revision": FINBERT_REVISION},
        },
    }
    if include_encoder:
        config["scorers"]["encoder"] = {
            "base": encoder.BASE_MODEL,
            "revision": encoder.BASE_REVISION,
            "train": asdict(encoder.TrainConfig()),
        }
    if llm is not None:
        config["scorers"]["llm"] = dict(llm)
    return config


def _fingerprint(rows: Sequence[LabelledSentence]) -> str:
    return hashlib.sha256(
        canonical_json([[s.sentence_id, s.text, s.stance.value] for s in rows]).encode()
    ).hexdigest()


def cached_test_encoder_predictions(
    dev: Sequence[LabelledSentence],
    test: Sequence[LabelledSentence],
    cache_dir: Path,
    run_id: str,
    *,
    config: encoder.TrainConfig | None = None,
    fit: Callable[[Sequence[LabelledSentence]], Any] | None = None,
) -> tuple[list[Stance], bool]:
    """Encoder trained once on all of dev, predicting on test, cached by full fingerprint."""
    config = config or encoder.TrainConfig()
    key = hashlib.sha256(
        canonical_json(
            {
                "base": encoder.BASE_MODEL,
                "revision": encoder.BASE_REVISION,
                "train": asdict(config),
                "split": SPLIT_NAME,
                "dev": _fingerprint(dev),
                "test": _fingerprint(test),
            }
        ).encode()
    ).hexdigest()[:16]
    path = cache_dir / f"encoder_test_{key}.json"
    if path.exists():
        cached = json.loads(path.read_text())
        return [Stance(cached[s.sentence_id]) for s in test], True

    def default_fit(train: Sequence[LabelledSentence]) -> Any:
        return encoder.fit([s.text for s in train], [s.stance for s in train], config)

    fitted = (fit or default_fit)(dev)
    items = [ScoreInput(s.sentence_id, s.text) for s in test]
    scores = fitted.score(items, run_id)
    cache_dir.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({s.sentence_id: s.stance.value for s in scores}))
    return [s.stance for s in scores], False


def real_test_predictions(
    raw_root: Path,
    cache_dir: Path,
    *,
    include_encoder: bool,
    llm: LLMScorer | None = None,
) -> TestPredict:
    """Predictions from every real scorer on the held-out test split (fitted on dev only)."""

    def predict(
        dev: Sequence[LabelledSentence],
        test: Sequence[LabelledSentence],
        run_id: str,
    ) -> dict[str, list[Stance]]:
        items = [ScoreInput(s.sentence_id, s.text) for s in test]
        scorers = [
            MajorityScorer.fit(s.stance for s in dev),
            LMToneScorer.from_raw(raw_root),
            WordListScorer.from_file(HAND_LIST, "hand_list_v1"),
            FinBertScorer.load(),
        ]
        if llm is not None:
            scorers.append(llm)
        predicted = {
            scorer.name: [p.stance for p in scorer.score(items, run_id)] for scorer in scorers
        }
        if llm is not None and llm.excluded:
            raise ExcludedSentencesError(
                f"{len(llm.excluded)} sentences failed validation twice: {llm.excluded[:5]}..."
            )
        if include_encoder:
            predicted["encoder"], _ = cached_test_encoder_predictions(dev, test, cache_dir, run_id)
        return predicted

    return predict


def eval_test(
    conn: duckdb.DuckDBPyConnection,
    repo: Path,
    raw_root: Path,
    frozen_run_id: str,
    predict: TestPredict,
    config: Mapping[str, Any],
    *,
    labelled_files: Mapping[str, str] = LABELLED_FILES,
    now: Callable[[], datetime] = lambda: datetime.now(UTC),
) -> tuple[dict[str, Any], Run]:
    """Score the frozen setup on the held-out test split and record the run.

    Refuses on a dirty git tree or an unverified `frozen_run_id` before reading any test row.
    """
    started_at = now()
    state = git_state(repo)
    if state.dirty:
        raise DirtyTreeError("uncommitted changes: commit them first before reading the test split")
    verify_frozen_run(conn, frozen_run_id, llm=config.get("scorers", {}).get("llm"))
    run_id = new_run_id(state.sha, started_at)

    dev = load_labelled(raw_root, "dev", files=dict(labelled_files))
    test = load_labelled(raw_root, "test", frozen_run_id=frozen_run_id, files=dict(labelled_files))
    predicted = predict(dev, test, run_id)
    metrics = build_metrics([s.stance for s in test], [s.year for s in test], predicted)
    run = record_run(conn, repo, run_id, config, metrics, started_at, state.sha)
    return metrics, run
