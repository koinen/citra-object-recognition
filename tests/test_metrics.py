import pytest

from citra4.evaluate import Prediction, summarize_predictions


def test_failures_count_as_errors_and_stay_in_confusion_matrix():
    predictions = [
        Prediction("1.jpg", "rock", "rock", None, 1.0),
        Prediction("2.jpg", "rock", "paper", None, 2.0),
        Prediction("3.jpg", "paper", "paper", None, 3.0),
        Prediction("4.jpg", "paper", None, None, None),
        Prediction("5.jpg", "scissors", "rock", None, 4.0),
        Prediction("6.jpg", "scissors", None, None, 5.0),
    ]

    metrics, counts = summarize_predictions(predictions, ("rock", "paper", "scissors"))

    assert metrics.image_count == 6
    assert metrics.accuracy == pytest.approx(1 / 3)
    assert metrics.macro_f1 == pytest.approx(1 / 3)
    assert metrics.failure_count == 2
    assert metrics.mean_time_ms == pytest.approx(3.0)
    assert metrics.timed_images == 5
    assert counts.tolist() == [[1, 1, 0, 0], [0, 1, 0, 1], [1, 0, 0, 1]]


def test_all_undecodable_images_have_no_mean_time():
    predictions = [Prediction("unreadable.jpg", "rock", None, None, None)]

    metrics, counts = summarize_predictions(predictions, ("rock", "paper", "scissors"))

    assert metrics.accuracy == metrics.macro_f1 == 0
    assert metrics.failure_count == 1
    assert metrics.mean_time_ms is None
    assert metrics.timed_images == 0
    assert counts.tolist() == [[0, 0, 0, 1], [0, 0, 0, 0], [0, 0, 0, 0]]
