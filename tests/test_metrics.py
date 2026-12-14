import pytest

from cbce.eval.metrics import calibration, evaluate
from cbce.store.schema import Stance

H, N, D = Stance.HAWKISH, Stance.NEUTRAL, Stance.DOVISH


@pytest.mark.parametrize(
    ("truth", "predicted", "expected_macro_f1"),
    [
        pytest.param([H, N, D], [H, N, D], 1.0, id="perfect"),
        pytest.param([H, N, D], [N, D, H], 0.0, id="everything_wrong"),
        # H: P 1, R 1/2, F1 2/3. D: P 1/2, R 1, F1 2/3. N: F1 1. Macro = (2/3 + 2/3 + 1) / 3.
        pytest.param([H, H, D, N], [H, D, D, N], 7 / 9, id="worked_example"),
        # Always hawkish on [H, H, D, N]: H F1 2/3; D and N undefined so 0. Macro = 2/9.
        pytest.param([H, H, D, N], [H, H, H, H], 2 / 9, id="single_class_prediction"),
    ],
)
def test_macro_f1(truth: list[Stance], predicted: list[Stance], expected_macro_f1: float) -> None:
    # Arrange: labels worked out by hand in the case ids

    # Act
    report = evaluate(truth, predicted)

    # Assert
    assert report.macro_f1 == pytest.approx(expected_macro_f1)


def test_per_class_precision_recall_f1_and_support() -> None:
    # Arrange
    truth, predicted = [H, H, D, N], [H, D, D, N]

    # Act
    report = evaluate(truth, predicted)

    # Assert
    hawkish, dovish = report.per_class[H], report.per_class[D]
    assert (hawkish.precision, hawkish.recall, hawkish.support) == (1.0, 0.5, 2)
    assert hawkish.f1 == pytest.approx(2 / 3)
    assert (dovish.precision, dovish.recall, dovish.support) == (0.5, 1.0, 1)


def test_confusion_counts_true_against_predicted() -> None:
    # Arrange
    truth, predicted = [H, H, D, N], [H, D, D, N]

    # Act
    report = evaluate(truth, predicted)

    # Assert
    assert report.confusion == {(H, H): 1, (H, D): 1, (D, D): 1, (N, N): 1}
    assert report.n == 4


def test_a_class_with_no_true_examples_scores_zero_not_an_error() -> None:
    # Arrange: no neutral examples and no neutral predictions
    truth, predicted = [H, D], [H, D]

    # Act
    report = evaluate(truth, predicted)

    # Assert
    assert report.per_class[N].f1 == 0.0
    assert report.per_class[N].support == 0
    assert report.macro_f1 == pytest.approx(2 / 3)


@pytest.mark.parametrize(
    ("truth", "predicted"),
    [
        pytest.param([H, D], [H], id="length_mismatch"),
        pytest.param([], [], id="empty"),
    ],
)
def test_invalid_input_raises(truth: list[Stance], predicted: list[Stance]) -> None:
    # Arrange: inputs that cannot be scored

    # Act / Assert
    with pytest.raises(ValueError):
        evaluate(truth, predicted)


def test_calibration_perfect_reliability_has_zero_ece() -> None:
    # 2 predictions at 0.5 (1 right -> 0.5 accuracy) and 2 at 1.0 (both right -> 1.0 accuracy).
    truth = [H, H, D, N]
    predicted = [H, D, D, N]
    confidences = [0.5, 0.5, 1.0, 1.0]

    report = calibration(truth, predicted, confidences, n_bins=10)

    assert report.n == 4
    assert report.ece == pytest.approx(0.0)
    assert [(b.low, b.high, b.count, b.accuracy) for b in report.bins] == [
        (0.5, 0.6, 2, pytest.approx(0.5)),
        (0.9, 1.0, 2, pytest.approx(1.0)),
    ]


def test_calibration_detects_overconfident_coarse_predictions() -> None:
    # Every prediction rated 0.95, only half are right -> ECE = 0.45 in one populated bin.
    truth = [H, H, D, N]
    predicted = [H, N, D, H]
    confidences = [0.95, 0.95, 0.95, 0.95]

    report = calibration(truth, predicted, confidences, n_bins=10)

    assert len(report.bins) == 1
    assert report.bins[0].mean_confidence == pytest.approx(0.95)
    assert report.bins[0].accuracy == pytest.approx(0.5)
    assert report.ece == pytest.approx(0.45)


@pytest.mark.parametrize(
    ("truth", "predicted", "confidences"),
    [
        pytest.param([H], [H], [1.2], id="above_one"),
        pytest.param([H], [H], [-0.1], id="below_zero"),
        pytest.param([H, D], [H], [0.5], id="length_mismatch"),
        pytest.param([], [], [], id="empty"),
    ],
)
def test_calibration_rejects_invalid_inputs(
    truth: list[Stance], predicted: list[Stance], confidences: list[float]
) -> None:
    with pytest.raises(ValueError):
        calibration(truth, predicted, confidences)
