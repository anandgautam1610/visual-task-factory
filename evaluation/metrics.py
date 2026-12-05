"""Answer normalization and accuracy aggregation utilities."""

from __future__ import annotations

import re
from collections import defaultdict
from typing import Any

NUMBER_WORDS: dict[str, str] = {
    "zero": "0",
    "one": "1",
    "two": "2",
    "three": "3",
    "four": "4",
    "five": "5",
    "six": "6",
    "seven": "7",
    "eight": "8",
    "nine": "9",
    "ten": "10",
    "eleven": "11",
    "twelve": "12",
    "thirteen": "13",
    "fourteen": "14",
    "fifteen": "15",
    "sixteen": "16",
    "seventeen": "17",
    "eighteen": "18",
    "nineteen": "19",
    "twenty": "20",
}

_ARTICLES = {"a", "an", "the"}
_TRAILING_DECIMAL_ZERO_RE = re.compile(r"\b(\d+)\.0+\b")
_PUNCTUATION_RE = re.compile(r"[^\w\s]")
_PREFIX_PHRASE_RE = re.compile(
    r"^(?:the answer is|answer is|there are|there is|it is|its|i see)\s+"
)


def normalize_answer(answer: Any) -> str:
    """Normalize an answer for fair VQA comparison.

    Lowercases text, strips trailing '.0' on whole numbers, removes punctuation
    and articles ('a', 'an', 'the'), strips common short-sentence prefixes, and
    converts number words ('zero', 'one'–'twenty') to digit strings.
    """
    if answer is None:
        return ""

    text = str(answer).strip().lower()
    text = _TRAILING_DECIMAL_ZERO_RE.sub(r"\1", text)
    text = _PUNCTUATION_RE.sub("", text)
    text = " ".join(text.split())
    text = _PREFIX_PHRASE_RE.sub("", text)

    tokens = [
        NUMBER_WORDS.get(token, token)
        for token in text.split()
        if token not in _ARTICLES
    ]
    return " ".join(tokens)


def is_correct(expected: Any, predicted: Any) -> bool:
    """Return True if normalized expected and predicted answers match.

    Supports exact normalized equality as well as extracting a matching key
    phrase/token when the model emits a short sentence instead of a single word.
    """
    raw_predicted = str(predicted or "").strip()
    if raw_predicted.upper().startswith("ERROR:"):
        return False

    norm_expected = normalize_answer(expected)
    norm_predicted = normalize_answer(predicted)
    if not norm_expected or not norm_predicted:
        return False
    if norm_expected == norm_predicted:
        return True

    # Short-sentence fallback: match key phrase/token without matching negated phrases.
    pred_tokens = norm_predicted.split()
    if len(pred_tokens) <= 8 and "not" not in pred_tokens:
        if f" {norm_expected} " in f" {norm_predicted} ":
            return True

    return False


def _aggregate_bucket(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute total, correct count, and accuracy for a slice of result rows."""
    total = len(rows)
    correct = sum(1 for row in rows if bool(row.get("correct")))
    accuracy = round(correct / total, 4) if total > 0 else 0.0
    return {
        "total": total,
        "correct": correct,
        "accuracy": accuracy,
    }


def _group_metrics(rows: list[dict[str, Any]], field: str) -> dict[str, dict[str, Any]]:
    """Group rows by a metadata field and compute accuracy per group."""
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        key = str(row.get(field) or "unknown")
        grouped[key].append(row)
    return {key: _aggregate_bucket(grouped[key]) for key in sorted(grouped)}


def compute_summary_metrics(results: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute overall, per-category, per-difficulty, and per-model accuracy metrics."""
    models_grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in results:
        model_name = str(row.get("model") or "unknown")
        models_grouped[model_name].append(row)

    by_model = {
        model_name: {
            "overall": _aggregate_bucket(model_rows),
            "by_category": _group_metrics(model_rows, "category"),
            "by_difficulty": _group_metrics(model_rows, "difficulty"),
        }
        for model_name, model_rows in sorted(models_grouped.items())
    }

    return {
        "overall": _aggregate_bucket(results),
        "by_category": _group_metrics(results, "category"),
        "by_difficulty": _group_metrics(results, "difficulty"),
        "by_model": by_model,
    }
