"""Answer normalization, strict answer matching, and accuracy aggregation."""

from __future__ import annotations

import re
from collections import defaultdict
from typing import Any, Sequence

NUMBER_WORDS: dict[str, str] = {
    "zero": "0", "none": "0", "one": "1", "two": "2", "three": "3", "four": "4",
    "five": "5", "six": "6", "seven": "7", "eight": "8", "nine": "9", "ten": "10",
    "eleven": "11", "twelve": "12", "thirteen": "13", "fourteen": "14", "fifteen": "15",
    "sixteen": "16", "seventeen": "17", "eighteen": "18", "nineteen": "19", "twenty": "20",
}

COLOR_WORDS = {"red", "blue", "green", "yellow", "orange", "purple"}
SHAPE_WORDS = {"circle", "square", "triangle"}
YES_NO_WORDS = {"yes", "no"}
NEGATION_WORDS = {"not", "isnt", "arent", "dont", "doesnt", "cant", "cannot", "never", "wasnt", "werent", "nor"}
MAX_SENTENCE_TOKENS = 8

_ARTICLES = {"a", "an", "the"}
_TRAILING_DECIMAL_ZERO_RE = re.compile(r"\b(\d+)\.0+\b")
_PUNCTUATION_RE = re.compile(r"[^\w\s]")
_PREFIX_PHRASE_RE = re.compile(r"^(?:the answer is|answer is|there are|there is|it is|its|i see)\s+")


def normalize_answer(answer: Any) -> str:
    """Lowercase, drop punctuation/articles/common prefixes, number words -> digits."""
    if answer is None:
        return ""
    text = str(answer).strip().lower()
    text = _TRAILING_DECIMAL_ZERO_RE.sub(r"\1", text)
    text = _PUNCTUATION_RE.sub("", text)
    text = " ".join(text.split())
    text = _PREFIX_PHRASE_RE.sub("", text)
    tokens = [NUMBER_WORDS.get(tok, tok) for tok in text.split() if tok not in _ARTICLES]
    return " ".join(tokens)


def _singular_shape(token: str) -> str:
    return token[:-1] if token.endswith("s") and token[:-1] in SHAPE_WORDS else token


def _answer_kind(expected_norm: str) -> str | None:
    if expected_norm in COLOR_WORDS:
        return "color"
    if expected_norm in SHAPE_WORDS:
        return "shape"
    if expected_norm in YES_NO_WORDS:
        return "yesno"
    if expected_norm.isdigit():
        return "number"
    return None


def _candidate_tokens(tokens: Sequence[str], kind: str) -> set[str]:
    """Whole-token (word-boundary) candidates of the SAME kind as the expected answer."""
    if kind == "number":
        return {t for t in tokens if t.isdigit()}
    if kind == "color":
        return {t for t in tokens if t in COLOR_WORDS}
    if kind == "shape":
        return {s for s in map(_singular_shape, tokens) if s in SHAPE_WORDS}
    return {t for t in tokens if t in YES_NO_WORDS}


def is_correct(expected: Any, predicted: Any) -> bool:
    """Strict match between the expected answer and a model reply.

    * exact match after normalization -> correct
    * otherwise the reply must be a SHORT sentence, contain NO negation, and
      contain exactly ONE answer-word of the expected kind, equal to the
      expected answer. Matching is by whole tokens, so "unknown" can never
      match "no" and hedges such as "square or circle" or "yes or no" fail.
    """
    raw_predicted = str(predicted or "").strip()
    if not raw_predicted or raw_predicted.upper().startswith("ERROR:"):
        return False

    norm_expected = normalize_answer(expected)
    norm_predicted = normalize_answer(predicted)
    if not norm_expected or not norm_predicted:
        return False
    if norm_expected == norm_predicted:
        return True

    tokens = norm_predicted.split()
    if len(tokens) > MAX_SENTENCE_TOKENS or any(t in NEGATION_WORDS for t in tokens):
        return False

    kind = _answer_kind(norm_expected)
    if kind is None:
        return False
    return _candidate_tokens(tokens, kind) == {norm_expected}


# ---------------------------------------------------------------------------
# aggregation
# ---------------------------------------------------------------------------


def _bucket(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Primary accuracy counts every unanswered question as WRONG.

    ``accuracy_answered_only`` is reported next to it so the two can be compared;
    ``coverage`` is the share of questions that got a usable (status "ok") answer.
    """
    total = len(rows)
    answered = sum(1 for r in rows if r.get("status", "ok") == "ok")
    correct = sum(1 for r in rows if bool(r.get("correct")))
    return {
        "total": total,
        "answered_ok": answered,
        "correct": correct,
        "accuracy": round(correct / total, 4) if total else 0.0,
        "accuracy_answered_only": round(correct / answered, 4) if answered else 0.0,
        "coverage": round(answered / total, 4) if total else 0.0,
    }


def _group(rows: list[dict[str, Any]], field: str) -> dict[str, dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[str(row.get(field) or "unknown")].append(row)
    return {key: _bucket(grouped[key]) for key in sorted(grouped)}


def _complete_with_missing(
    model_rows: list[dict[str, Any]],
    question_index: Sequence[dict[str, Any]],
) -> list[dict[str, Any]]:
    """One outcome per expected question; never-attempted questions become status "missing"."""
    by_key = {(str(r["image_id"]), str(r["question_id"])): r for r in model_rows}
    outcomes: list[dict[str, Any]] = []
    for q in question_index:
        key = (str(q["image_id"]), str(q["question_id"]))
        row = by_key.get(key)
        if row is not None:
            outcomes.append(row)
        else:
            outcomes.append(
                {
                    "image_id": key[0],
                    "question_id": key[1],
                    "category": q.get("category", "unknown"),
                    "difficulty": q.get("difficulty", "unknown"),
                    "status": "missing",
                    "correct": False,
                }
            )
    return outcomes


def compute_summary_metrics(
    results: list[dict[str, Any]],
    question_index: Sequence[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Overall / per-category / per-difficulty / per-model metrics.

    Pass ``question_index`` (one dict per dataset question with image_id,
    question_id, category, difficulty) so unanswered questions count against
    each model. Without it, only the rows present are counted.
    """
    models_grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in results:
        models_grouped[str(row.get("model") or "unknown")].append(row)

    per_model_rows: dict[str, list[dict[str, Any]]] = {}
    for model_name in sorted(models_grouped):
        rows = models_grouped[model_name]
        per_model_rows[model_name] = _complete_with_missing(rows, question_index) if question_index else rows

    by_model = {
        name: {
            "overall": _bucket(rows),
            "by_category": _group(rows, "category"),
            "by_difficulty": _group(rows, "difficulty"),
        }
        for name, rows in per_model_rows.items()
    }
    all_rows = [r for rows in per_model_rows.values() for r in rows]

    return {
        "n_questions": len(question_index) if question_index else None,
        "n_scenes": len({str(q["image_id"]) for q in question_index}) if question_index else None,
        "models": sorted(per_model_rows),
        "overall": _bucket(all_rows),
        "by_category": _group(all_rows, "category"),
        "by_difficulty": _group(all_rows, "difficulty"),
        "by_model": by_model,
    }
