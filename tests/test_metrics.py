import pytest

from grammar_app.metrics import count_edits, precision_recall_f05

WRONG = "She go to school yesterday."
RIGHT = "She went to school yesterday."


def test_counts():
    assert count_edits(WRONG, RIGHT, RIGHT) == (1, 0, 0)       # fixed
    assert count_edits(WRONG, WRONG, RIGHT) == (0, 0, 1)       # missed
    assert count_edits(RIGHT, "She went to a school yesterday.", RIGHT) == (0, 1, 0)  # damaged


def test_f05_prefers_precision():
    high_precision = precision_recall_f05(5, 0, 5)[2]
    high_recall = precision_recall_f05(5, 5, 0)[2]
    assert high_precision > high_recall
    assert precision_recall_f05(8, 2, 8)[2] == pytest.approx(0.7143, abs=1e-3)
    assert precision_recall_f05(0, 1, 1) == (0.0, 0.0, 0.0)
