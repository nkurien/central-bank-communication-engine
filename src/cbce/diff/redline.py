"""Sentence- and word-level redline diffs between consecutive releases."""

import re
from collections.abc import Sequence
from dataclasses import dataclass
from difflib import SequenceMatcher
from enum import StrEnum
from typing import Literal

from cbce.store.schema import Sentence

_WORD_TOKENS = re.compile(r"\S+|\s+")
_SIMILARITY_THRESHOLD = 0.45


class DiffKind(StrEnum):
    UNCHANGED = "unchanged"
    ADDED = "added"
    REMOVED = "removed"
    MODIFIED = "modified"


@dataclass(frozen=True)
class WordSpan:
    op: Literal["equal", "delete", "insert"]
    text: str


@dataclass(frozen=True)
class SentenceDiff:
    kind: DiffKind
    prev_sentence_id: str | None
    curr_sentence_id: str | None
    prev_text: str | None
    curr_text: str | None
    word_spans: tuple[WordSpan, ...] = ()


@dataclass(frozen=True)
class StatementRedline:
    prev_doc_id: str | None
    curr_doc_id: str
    items: tuple[SentenceDiff, ...]
    added: int
    removed: int
    modified: int
    unchanged: int


def word_diff(before: str, after: str) -> tuple[WordSpan, ...]:
    """Inline word-level diff spans between two versions of a sentence."""
    a = _WORD_TOKENS.findall(before)
    b = _WORD_TOKENS.findall(after)
    matcher = SequenceMatcher(a=a, b=b, autojunk=False)
    spans: list[WordSpan] = []
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            spans.append(WordSpan("equal", "".join(a[i1:i2])))
        elif tag == "delete":
            spans.append(WordSpan("delete", "".join(a[i1:i2])))
        elif tag == "insert":
            spans.append(WordSpan("insert", "".join(b[j1:j2])))
        elif tag == "replace":
            spans.append(WordSpan("delete", "".join(a[i1:i2])))
            spans.append(WordSpan("insert", "".join(b[j1:j2])))
    return tuple(spans)


def _pair_replacements(
    prev_slice: Sequence[Sentence],
    curr_slice: Sequence[Sentence],
    threshold: float = _SIMILARITY_THRESHOLD,
) -> list[SentenceDiff]:
    """Pair sufficiently similar sentences inside a replace hunk as MODIFIED."""
    candidates: list[tuple[float, int, int]] = []
    for pi, ps in enumerate(prev_slice):
        for ci, cs in enumerate(curr_slice):
            ratio = SequenceMatcher(a=ps.text.split(), b=cs.text.split(), autojunk=False).ratio()
            if ratio >= threshold:
                candidates.append((ratio, pi, ci))
    candidates.sort(key=lambda item: (-item[0], item[1], item[2]))

    matched_prev: dict[int, int] = {}
    matched_curr: set[int] = set()
    for _, pi, ci in candidates:
        if pi not in matched_prev and ci not in matched_curr:
            matched_prev[pi] = ci
            matched_curr.add(ci)

    # Emit removals first for unmatched previous sentences, then current sentences in order
    # (either paired MODIFIED or ADDED).
    items: list[SentenceDiff] = []
    for pi, ps in enumerate(prev_slice):
        if pi not in matched_prev:
            items.append(SentenceDiff(DiffKind.REMOVED, ps.sentence_id, None, ps.text, None))

    curr_to_prev = {ci: pi for pi, ci in matched_prev.items()}
    for ci, cs in enumerate(curr_slice):
        if ci in curr_to_prev:
            ps = prev_slice[curr_to_prev[ci]]
            items.append(
                SentenceDiff(
                    DiffKind.MODIFIED,
                    ps.sentence_id,
                    cs.sentence_id,
                    ps.text,
                    cs.text,
                    word_diff(ps.text, cs.text),
                )
            )
        else:
            items.append(SentenceDiff(DiffKind.ADDED, None, cs.sentence_id, None, cs.text))
    return items


def diff_statements(
    prev_doc_id: str | None,
    prev_sentences: Sequence[Sentence],
    curr_doc_id: str,
    curr_sentences: Sequence[Sentence],
) -> StatementRedline:
    """Compute a sentence-level redline between two consecutive statements."""
    prev_sorted = sorted(prev_sentences, key=lambda s: s.position)
    curr_sorted = sorted(curr_sentences, key=lambda s: s.position)

    if prev_doc_id is None:
        items = tuple(
            SentenceDiff(DiffKind.ADDED, None, s.sentence_id, None, s.text) for s in curr_sorted
        )
        return StatementRedline(None, curr_doc_id, items, len(items), 0, 0, 0)

    matcher = SequenceMatcher(
        a=[s.text for s in prev_sorted],
        b=[s.text for s in curr_sorted],
        autojunk=False,
    )
    items_list: list[SentenceDiff] = []
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            for ps, cs in zip(prev_sorted[i1:i2], curr_sorted[j1:j2], strict=True):
                items_list.append(
                    SentenceDiff(
                        DiffKind.UNCHANGED, ps.sentence_id, cs.sentence_id, ps.text, cs.text
                    )
                )
        elif tag == "delete":
            for ps in prev_sorted[i1:i2]:
                items_list.append(
                    SentenceDiff(DiffKind.REMOVED, ps.sentence_id, None, ps.text, None)
                )
        elif tag == "insert":
            for cs in curr_sorted[j1:j2]:
                items_list.append(SentenceDiff(DiffKind.ADDED, None, cs.sentence_id, None, cs.text))
        elif tag == "replace":
            items_list.extend(_pair_replacements(prev_sorted[i1:i2], curr_sorted[j1:j2]))

    items = tuple(items_list)
    return StatementRedline(
        prev_doc_id=prev_doc_id,
        curr_doc_id=curr_doc_id,
        items=items,
        added=sum(1 for x in items if x.kind is DiffKind.ADDED),
        removed=sum(1 for x in items if x.kind is DiffKind.REMOVED),
        modified=sum(1 for x in items if x.kind is DiffKind.MODIFIED),
        unchanged=sum(1 for x in items if x.kind is DiffKind.UNCHANGED),
    )
