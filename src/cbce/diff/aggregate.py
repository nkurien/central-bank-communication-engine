"""Document-level stance aggregation and release-to-release score diffs.

Document scores are always computed deterministically from sentence scores (never produced by
the model). Scores are unweighted `(n_hawkish - n_dovish) / n_sentences` in [-1, 1], so every
scorer is on the exact same scale regardless of confidence calibration.
"""

from collections import defaultdict
from collections.abc import Mapping, Sequence

from cbce.store.schema import DocScore, Stance, StanceScore, Topic


def net_stance_score(scores: Sequence[StanceScore]) -> float:
    """Unweighted share hawkish minus share dovish, in [-1.0, 1.0]."""
    if not scores:
        raise ValueError("cannot compute a document score from zero sentences")
    hawkish = sum(1 for s in scores if s.stance is Stance.HAWKISH)
    dovish = sum(1 for s in scores if s.stance is Stance.DOVISH)
    return (hawkish - dovish) / len(scores)


def aggregate_documents(
    doc_ids_in_order: Sequence[str],
    sentence_to_doc: Mapping[str, str],
    scores: Sequence[StanceScore],
    *,
    include_topics: bool = False,
) -> list[DocScore]:
    """Compute overall (and optionally per-topic) DocScore rows in chronological order.

    `doc_ids_in_order` must be ordered chronologically for one (bank, doc_type) stream so each
    `diff_vs_previous` uses only the immediately preceding release (point-in-time).
    """
    if not scores:
        return []

    scorers = {s.scorer for s in scores}
    run_ids = {s.run_id for s in scores}
    if len(scorers) != 1 or len(run_ids) != 1:
        raise ValueError("aggregate_documents expects scores from one scorer and one run_id")
    (scorer,) = scorers
    (run_id,) = run_ids

    by_doc: dict[str, list[StanceScore]] = defaultdict(list)
    for score in scores:
        if score.sentence_id not in sentence_to_doc:
            raise KeyError(f"unknown sentence_id {score.sentence_id!r}")
        by_doc[sentence_to_doc[score.sentence_id]].append(score)

    results: list[DocScore] = []
    prev_overall: float | None = None
    prev_topics: dict[Topic, float] = {}

    for doc_id in doc_ids_in_order:
        doc_scores = by_doc.get(doc_id)
        if not doc_scores:
            continue

        overall = net_stance_score(doc_scores)
        diff = None if prev_overall is None else overall - prev_overall
        results.append(
            DocScore(
                doc_id=doc_id,
                scorer=scorer,
                topic=None,
                score=overall,
                diff_vs_previous=diff,
                run_id=run_id,
            )
        )
        prev_overall = overall

        if include_topics:
            by_topic: dict[Topic, list[StanceScore]] = defaultdict(list)
            for s in doc_scores:
                by_topic[s.topic].append(s)
            current_topics: dict[Topic, float] = {}
            for topic in sorted(by_topic, key=lambda t: t.value):
                t_score = net_stance_score(by_topic[topic])
                t_diff = None if topic not in prev_topics else t_score - prev_topics[topic]
                results.append(
                    DocScore(
                        doc_id=doc_id,
                        scorer=scorer,
                        topic=topic,
                        score=t_score,
                        diff_vs_previous=t_diff,
                        run_id=run_id,
                    )
                )
                current_topics[topic] = t_score
            prev_topics = current_topics

    return results
