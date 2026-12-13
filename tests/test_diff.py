import pytest

from cbce.diff.aggregate import aggregate_documents, net_stance_score
from cbce.diff.redline import DiffKind, diff_statements, word_diff
from cbce.store.schema import Sentence, Stance, StanceScore, Topic


def make_score(
    sentence_id: str,
    stance: Stance,
    *,
    scorer: str = "llm",
    topic: Topic = Topic.INFLATION,
    run_id: str = "run-1",
) -> StanceScore:
    return StanceScore(
        sentence_id=sentence_id,
        scorer=scorer,
        topic=topic,
        stance=stance,
        confidence=0.8,
        run_id=run_id,
    )


def test_net_stance_score_is_unweighted_hawkish_minus_dovish_share() -> None:
    scores = [
        make_score("s1", Stance.HAWKISH),
        make_score("s2", Stance.HAWKISH),
        make_score("s3", Stance.DOVISH),
        make_score("s4", Stance.NEUTRAL),
    ]
    assert net_stance_score(scores) == pytest.approx(0.25)


def test_net_stance_score_refuses_empty() -> None:
    with pytest.raises(ValueError, match="zero sentences"):
        net_stance_score([])


def test_aggregate_documents_computes_point_in_time_diffs_in_order() -> None:
    # d1: +0.5, d2: -0.5 (diff -1.0), d3: 0.0 (diff +0.5)
    sent_to_doc = {"s1": "d1", "s2": "d1", "s3": "d2", "s4": "d2", "s5": "d3"}
    scores = [
        make_score("s1", Stance.HAWKISH),
        make_score("s2", Stance.NEUTRAL),
        make_score("s3", Stance.DOVISH),
        make_score("s4", Stance.NEUTRAL),
        make_score("s5", Stance.NEUTRAL),
    ]

    docs = aggregate_documents(["d1", "d2", "d3"], sent_to_doc, scores)

    assert [(d.doc_id, d.topic, d.score, d.diff_vs_previous) for d in docs] == [
        ("d1", None, pytest.approx(0.5), None),
        ("d2", None, pytest.approx(-0.5), pytest.approx(-1.0)),
        ("d3", None, pytest.approx(0.0), pytest.approx(0.5)),
    ]


def test_aggregate_documents_with_topics_diffs_only_against_immediately_preceding_doc() -> None:
    # d1 has inflation (+1.0); d2 has labour (-1.0) only; d3 has inflation (+1.0) again.
    # d3 inflation diff must be None because d2 did not mention inflation.
    sent_to_doc = {"s1": "d1", "s2": "d2", "s3": "d3"}
    scores = [
        make_score("s1", Stance.HAWKISH, topic=Topic.INFLATION),
        make_score("s2", Stance.DOVISH, topic=Topic.LABOUR),
        make_score("s3", Stance.HAWKISH, topic=Topic.INFLATION),
    ]

    docs = aggregate_documents(["d1", "d2", "d3"], sent_to_doc, scores, include_topics=True)
    topic_rows = [(d.doc_id, d.topic, d.score, d.diff_vs_previous) for d in docs if d.topic]

    assert topic_rows == [
        ("d1", Topic.INFLATION, pytest.approx(1.0), None),
        ("d2", Topic.LABOUR, pytest.approx(-1.0), None),
        ("d3", Topic.INFLATION, pytest.approx(1.0), None),
    ]


def test_aggregate_documents_rejects_mixed_scorers() -> None:
    scores = [
        make_score("s1", Stance.HAWKISH, scorer="llm"),
        make_score("s2", Stance.DOVISH, scorer="encoder"),
    ]
    with pytest.raises(ValueError, match="one scorer"):
        aggregate_documents(["d1"], {"s1": "d1", "s2": "d1"}, scores)


def test_diff_statements_handles_first_release_as_all_added() -> None:
    curr = [
        Sentence(sentence_id="c1", doc_id="d1", position=0, text="Inflation remains elevated."),
        Sentence(sentence_id="c2", doc_id="d1", position=1, text="Job gains have been solid."),
    ]

    redline = diff_statements(None, [], "d1", curr)

    assert redline.prev_doc_id is None
    assert (redline.added, redline.removed, redline.modified, redline.unchanged) == (2, 0, 0, 0)
    assert all(item.kind is DiffKind.ADDED for item in redline.items)


def test_diff_statements_detects_unchanged_modified_removed_and_added() -> None:
    prev = [
        Sentence(sentence_id="p0", doc_id="d1", position=0, text="Inflation remains elevated."),
        Sentence(
            sentence_id="p1",
            doc_id="d1",
            position=1,
            text="Job gains have been strong in recent months.",
        ),
        Sentence(
            sentence_id="p2",
            doc_id="d1",
            position=2,
            text="The Committee is reducing its holdings of Treasury securities.",
        ),
    ]
    curr = [
        Sentence(sentence_id="c0", doc_id="d2", position=0, text="Inflation remains elevated."),
        Sentence(
            sentence_id="c1",
            doc_id="d2",
            position=1,
            text="Job gains have moderated in recent months.",
        ),
        Sentence(
            sentence_id="c2",
            doc_id="d2",
            position=2,
            text="Risks to achieving employment and inflation goals are roughly in balance.",
        ),
    ]

    redline = diff_statements("d1", prev, "d2", curr)

    assert (redline.unchanged, redline.modified, redline.removed, redline.added) == (1, 1, 1, 1)
    by_kind = {item.kind: item for item in redline.items}
    assert by_kind[DiffKind.UNCHANGED].curr_sentence_id == "c0"
    assert by_kind[DiffKind.MODIFIED].prev_sentence_id == "p1"
    assert by_kind[DiffKind.MODIFIED].curr_sentence_id == "c1"
    assert any(
        span.op == "delete" and "strong" in span.text
        for span in by_kind[DiffKind.MODIFIED].word_spans
    )
    assert any(
        span.op == "insert" and "moderated" in span.text
        for span in by_kind[DiffKind.MODIFIED].word_spans
    )
    assert by_kind[DiffKind.REMOVED].prev_sentence_id == "p2"
    assert by_kind[DiffKind.ADDED].curr_sentence_id == "c2"


def test_word_diff_reconstructs_before_and_after_exactly() -> None:
    before = "Economic activity has been expanding at a solid pace."
    after = "Economic activity has been expanding at a modest pace."
    spans = word_diff(before, after)

    rebuilt_before = "".join(s.text for s in spans if s.op in ("equal", "delete"))
    rebuilt_after = "".join(s.text for s in spans if s.op in ("equal", "insert"))
    assert rebuilt_before == before
    assert rebuilt_after == after
