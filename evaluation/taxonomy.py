"""Failure taxonomy + small statistics helpers (no Streamlit, fully unit-testable).

``classify_failure`` assigns every FAILED row to exactly ONE bucket. Rules are applied
in a fixed order and the first match wins, so buckets are mutually exclusive:

    1. API / empty response   status in {error, empty}        (not a reasoning failure)
    2. Format error           status == unparsed, or the reply cannot be read as an
                              answer of the expected type (no number, hedge, essay)
    3. Type-specific error    decided from expected vs. predicted (+ scene metadata)

Passing rows are never classified.
"""

from __future__ import annotations

import math
import re
from typing import Any, Mapping

from evaluation.metrics import (
    COLOR_WORDS,
    MAX_SENTENCE_TOKENS,
    SHAPE_WORDS,
    YES_NO_WORDS,
    _answer_kind,
    _candidate_tokens,
    normalize_answer,
)

API_ERROR = "API Error / Empty Response"
FORMAT_ERROR = "Format Error (Unparsed)"
OFF_BY_ONE = "Off-by-One Counting Error"
LARGE_COUNT = "Large Counting Error"
FALSE_POSITIVE = "Hallucination (False Positive)"
FALSE_NEGATIVE = "Missed Object (False Negative)"
SPATIAL_FLIP = "Spatial Relation Flip"
WRONG_OBJECT = "Wrong Object (Spatial)"
SIZE_ERROR = "Size Comparison Error"
ATTR_MIXUP = "Attribute Mix-up (in scene)"
ATTR_HALLUCINATION = "Attribute Hallucination (not in scene)"
ATTR_UNKNOWN_SCENE = "Attribute Error (scene unknown)"
OTHER = "Other Error"

FAILURE_BUCKETS: list[str] = [
    API_ERROR, FORMAT_ERROR, OFF_BY_ONE, LARGE_COUNT, FALSE_POSITIVE, FALSE_NEGATIVE,
    SPATIAL_FLIP, WRONG_OBJECT, SIZE_ERROR, ATTR_MIXUP, ATTR_HALLUCINATION,
    ATTR_UNKNOWN_SCENE, OTHER,
]

_WORD_RE = re.compile(r"\w+")


def scene_attributes(metadata: Mapping[str, Any] | None) -> dict[str, set[str]] | None:
    """Colors and shapes that really exist in a scene (None when metadata is unavailable)."""
    objects = (metadata or {}).get("objects")
    if not isinstance(objects, list) or not objects:
        return None
    return {
        "colors": {str(o.get("color", "")).lower() for o in objects},
        "shapes": {str(o.get("type", "")).lower() for o in objects},
    }


def _first_int(text: str) -> int | None:
    m = re.search(r"\d+", text)
    return int(m.group(0)) if m else None


def _pred_text(row: Mapping[str, Any]) -> str:
    value = row.get("parsed_prediction")
    if value is None or str(value).strip() == "" or str(value).lower() == "nan":
        value = row.get("predicted", "")
    return "" if value is None or str(value).lower() == "nan" else str(value)


def classify_failure(row: Mapping[str, Any], scene: Mapping[str, Any] | None = None) -> str:
    """Return the single failure bucket for a failed row. ``scene`` = ``scene_attributes(...)``."""
    status = str(row.get("status") or "ok").strip().lower()
    if status in ("error", "empty"):
        return API_ERROR
    if status == "unparsed":
        return FORMAT_ERROR

    predicted_raw = _pred_text(row)
    if not predicted_raw.strip() or predicted_raw.upper().startswith("ERROR:"):
        return API_ERROR  # legacy rows without a status column

    expected = normalize_answer(row.get("expected"))
    predicted = normalize_answer(predicted_raw)
    tokens = predicted.split()
    category = str(row.get("category") or "").strip().lower()
    kind = _answer_kind(expected)

    if len(tokens) > MAX_SENTENCE_TOKENS:
        return FORMAT_ERROR

    # ---- counting-style numeric answers --------------------------------
    if kind == "number":
        pred_num = _first_int(predicted)
        numbers = _candidate_tokens(tokens, "number")
        if pred_num is None or len(numbers) != 1:
            return FORMAT_ERROR
        return OFF_BY_ONE if abs(int(expected) - pred_num) == 1 else LARGE_COUNT

    # ---- yes / no answers ----------------------------------------------
    if kind == "yesno":
        found = _candidate_tokens(tokens, "yesno")
        if len(found) != 1:
            return FORMAT_ERROR
        if category == "spatial":
            return SPATIAL_FLIP
        if expected == "no":
            return FALSE_POSITIVE
        return FALSE_NEGATIVE

    # ---- color / shape answers -----------------------------------------
    if kind in ("color", "shape"):
        found = _candidate_tokens(tokens, kind)
        if len(found) > 1:
            return FORMAT_ERROR  # hedge such as "red or blue"
        if not found:
            if len(tokens) > 1:
                return FORMAT_ERROR  # sentence without a usable answer word
            return ATTR_HALLUCINATION  # one word that is not a known color/shape
        pred = next(iter(found))

        if category == "size" and pred in _WORD_RE.findall(str(row.get("question", "")).lower()):
            return SIZE_ERROR  # picked the other object named in the question

        pool_key = "colors" if kind == "color" else "shapes"
        if scene is None:
            return ATTR_UNKNOWN_SCENE
        in_scene = pred in scene[pool_key]
        if category == "spatial":
            return WRONG_OBJECT if in_scene else ATTR_HALLUCINATION
        return ATTR_MIXUP if in_scene else ATTR_HALLUCINATION

    return OTHER


def wilson_interval(correct: int, total: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson score interval for a proportion, as fractions in [0, 1]."""
    if total <= 0:
        return (0.0, 0.0)
    p = correct / total
    denom = 1 + z * z / total
    centre = (p + z * z / (2 * total)) / denom
    half = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


LOW_N = 30


def format_pct(correct: int, total: int) -> str:
    """'62.5% (n=40, 95% CI 47-76%)' with a warning marker when n < 30."""
    if total <= 0:
        return "n/a (n=0)"
    lo, hi = wilson_interval(correct, total)
    warn = " ⚠ low n" if total < LOW_N else ""
    return f"{correct / total:.1%} (n={total}, 95% CI {lo:.0%}–{hi:.0%}){warn}"
