"""Precision, Recall and F0.5, counted on word edits."""
from grammar_app.diff_utils import get_edits


def count_edits(original: str, prediction: str, reference: str) -> tuple[int, int, int]:
    """Return (right edits, wrong edits, missed edits)."""
    predicted = set(get_edits(original, prediction))
    expected = set(get_edits(original, reference))
    return len(predicted & expected), len(predicted - expected), len(expected - predicted)


def precision_recall_f05(right: int, wrong: int, missed: int) -> tuple[float, float, float]:
    precision = right / (right + wrong) if right + wrong else 1.0
    recall = right / (right + missed) if right + missed else 1.0
    if precision + recall == 0:
        return 0.0, 0.0, 0.0
    f05 = 1.25 * precision * recall / (0.25 * precision + recall)
    return precision, recall, f05
