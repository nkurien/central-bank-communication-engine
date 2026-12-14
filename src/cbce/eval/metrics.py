"""Sentence-level metrics: macro F1, per-class metrics, confusion matrix and calibration."""

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from cbce.store.schema import Stance

LABELS = (Stance.HAWKISH, Stance.NEUTRAL, Stance.DOVISH)


@dataclass(frozen=True)
class ClassMetrics:
    precision: float
    recall: float
    f1: float
    support: int  # true examples of this class


@dataclass(frozen=True)
class Report:
    n: int
    macro_f1: float
    per_class: dict[Stance, ClassMetrics]
    confusion: dict[tuple[Stance, Stance], int]  # (true, predicted) -> count


def _ratio(numerator: int, denominator: int) -> float:
    return numerator / denominator if denominator else 0.0  # undefined scores count as 0


def macro_f1_from_confusion(confusion: Mapping[tuple[Stance, Stance], int]) -> float:
    """Macro F1 from (true, predicted) counts. A class with no predictions or no examples
    scores 0, the same convention as `evaluate`.
    """
    total = 0.0
    for label in LABELS:
        true_positive = confusion.get((label, label), 0)
        predicted_total = sum(confusion.get((t, label), 0) for t in LABELS)
        support = sum(confusion.get((label, p), 0) for p in LABELS)
        total += _ratio(2 * true_positive, predicted_total + support)
    return total / len(LABELS)


def evaluate(truth: Sequence[Stance], predicted: Sequence[Stance]) -> Report:
    if len(truth) != len(predicted):
        raise ValueError(f"{len(truth)} labels but {len(predicted)} predictions")
    if not truth:
        raise ValueError("nothing to evaluate")

    confusion = Counter(zip(truth, predicted, strict=True))
    per_class: dict[Stance, ClassMetrics] = {}
    for label in LABELS:
        true_positive = confusion[(label, label)]
        predicted_total = sum(confusion[(t, label)] for t in LABELS)
        support = sum(confusion[(label, p)] for p in LABELS)
        precision = _ratio(true_positive, predicted_total)
        recall = _ratio(true_positive, support)
        f1 = _ratio(2 * true_positive, predicted_total + support)  # = 2PR / (P + R)
        per_class[label] = ClassMetrics(precision, recall, f1, support)

    macro_f1 = sum(m.f1 for m in per_class.values()) / len(LABELS)
    return Report(len(truth), macro_f1, per_class, dict(confusion))


@dataclass(frozen=True)
class CalibrationBin:
    low: float
    high: float
    count: int
    mean_confidence: float
    accuracy: float


@dataclass(frozen=True)
class CalibrationReport:
    n: int
    ece: float  # Expected Calibration Error: weighted mean |accuracy - mean_confidence|
    bins: tuple[CalibrationBin, ...]


def calibration(
    truth: Sequence[Stance],
    predicted: Sequence[Stance],
    confidences: Sequence[float],
    *,
    n_bins: int = 10,
) -> CalibrationReport:
    """Reliability bins and Expected Calibration Error across equal-width bins on [0, 1].

    Useful for comparing probabilistic scorers (e.g. softmax probabilities from FinBERT or the
    fine-tuned encoder) against coarse self-rated confidence values from an LLM.
    """
    if not (len(truth) == len(predicted) == len(confidences)):
        raise ValueError("truth, predicted and confidences must have the same length")
    if not truth:
        raise ValueError("nothing to evaluate")
    if n_bins < 1:
        raise ValueError("n_bins must be >= 1")

    buckets: list[list[tuple[float, bool]]] = [[] for _ in range(n_bins)]
    for t, p, c in zip(truth, predicted, confidences, strict=True):
        if not 0.0 <= c <= 1.0:
            raise ValueError(f"confidence {c!r} outside [0, 1]")
        idx = min(int(c * n_bins), n_bins - 1)  # 1.0 lands in the top bin
        buckets[idx].append((float(c), t is p))

    bins: list[CalibrationBin] = []
    ece = 0.0
    n = len(truth)
    for i, items in enumerate(buckets):
        if not items:
            continue
        low = i / n_bins
        high = (i + 1) / n_bins
        count = len(items)
        mean_conf = sum(c for c, _ in items) / count
        acc = sum(1 for _, ok in items if ok) / count
        ece += (count / n) * abs(acc - mean_conf)
        bins.append(CalibrationBin(low, high, count, mean_conf, acc))

    return CalibrationReport(n=n, ece=ece, bins=tuple(bins))
