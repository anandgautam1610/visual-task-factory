import pytest

from evaluation.metrics import compute_summary_metrics, is_correct, normalize_answer


@pytest.mark.parametrize(
    "expected,predicted,ok",
    [
        ("3", "3", True),
        ("3", "three", True),
        ("3", "There are 3", True),
        ("3", "3.0", True),
        ("3", "not 3", False),
        ("3", "3 or 4", False),
        ("square", "square or circle", False),
        ("square", "The square.", True),
        ("square", "squares", True),
        ("yes", "Yes.", True),
        ("yes", "yes or no", False),
        ("no", "no", True),
        ("no", "unknown", False),
        ("no", "none", False),
        ("no", "cannot tell", False),
        ("no", "no, there is not", False),  # negation -> rejected
        ("red", "It is red", True),
        ("red", "red and blue", False),
        ("red", "", False),
        ("red", "ERROR: boom", False),
        ("0", "none", True),
    ],
)
def test_is_correct(expected, predicted, ok):
    assert is_correct(expected, predicted) is ok


def test_normalize():
    assert normalize_answer("  The  Answer is THREE! ") == "3"


def test_summary_counts_missing_and_errors_as_wrong():
    index = [{"image_id": "I1", "question_id": f"Q{i}", "category": "counting", "difficulty": "easy"} for i in range(1, 5)]
    rows = [
        {"model": "m", "image_id": "I1", "question_id": "Q1", "category": "counting", "difficulty": "easy", "status": "ok", "correct": True},
        {"model": "m", "image_id": "I1", "question_id": "Q2", "category": "counting", "difficulty": "easy", "status": "ok", "correct": False},
        {"model": "m", "image_id": "I1", "question_id": "Q3", "category": "counting", "difficulty": "easy", "status": "error", "correct": False},
        # Q4 never attempted
    ]
    o = compute_summary_metrics(rows, index)["by_model"]["m"]["overall"]
    assert o["total"] == 4 and o["answered_ok"] == 2 and o["correct"] == 1
    assert o["accuracy"] == 0.25
    assert o["accuracy_answered_only"] == 0.5
    assert o["coverage"] == 0.5
