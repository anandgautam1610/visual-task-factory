"""Question specs: render the text and SOLVE the answer from scene metadata.

Every question is described by a small ``spec`` dict. Two pure functions turn a
spec into something usable:

* ``render(spec)``      -> the exact question text shown to the model
* ``solve(spec, meta)`` -> the ground-truth answer, or ``None`` when the
                           question would be ambiguous in this scene

The generator only keeps specs whose ``solve`` is not ``None``, and the
validator re-runs ``solve`` on every stored question, so an answer can never
silently disagree with the scene.

Ambiguity rules (all in pixels on the 512x512 canvas):

* A referent ("the red circle", "the only square") must match exactly ONE object.
* Position words ("leftmost", "on the right") need a clear winner:
  centre gap >= ``POS_MARGIN`` to the runner-up.
* Left-of / above relations need clearly separated bounding boxes:
  gap >= ``REL_MARGIN`` (bbox edge to bbox edge, no overlap in that axis).
* Size comparisons use the exact rendered pixel area and need ratio >= ``CMP_RATIO``;
  "largest/smallest <group>" needs ratio >= ``EXTREME_RATIO`` to the runner-up.
* Scenes never contain overlapping objects (generator ``GAP``), so geometric
  area is the visible area and every object listed in metadata is visible.
"""

from __future__ import annotations

from typing import Any

try:  # package import (pytest, python -m ...)
    from image_generator.generator import object_area
except ModuleNotFoundError:  # pragma: no cover - script usage fallback
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from image_generator.generator import object_area

POS_MARGIN = 25
REL_MARGIN = 10
CMP_RATIO = 1.3
EXTREME_RATIO = 1.15

EXTREMES = ("largest", "smallest", "leftmost", "rightmost", "topmost", "bottommost")
POSITION_AXES = ("left", "right", "top", "bottom")

Obj = dict[str, Any]
Spec = dict[str, Any]


# ---------------------------------------------------------------------------
# object selection helpers
# ---------------------------------------------------------------------------


def _lc(value: Any) -> str:
    return str(value).lower()


def objects_of(meta: dict[str, Any]) -> list[Obj]:
    return list(meta.get("objects", []))


def unique_by_pair(objs: list[Obj], color: str, shape: str) -> Obj | None:
    found = [o for o in objs if _lc(o["color"]) == color and _lc(o["type"]) == shape]
    return found[0] if len(found) == 1 else None


def unique_by_type(objs: list[Obj], shape: str) -> Obj | None:
    found = [o for o in objs if _lc(o["type"]) == shape]
    return found[0] if len(found) == 1 else None


def unique_by_color(objs: list[Obj], color: str) -> Obj | None:
    found = [o for o in objs if _lc(o["color"]) == color]
    return found[0] if len(found) == 1 else None


def resolve_extreme(group: list[Obj], extreme: str) -> Obj | None:
    """Return the clear winner of ``extreme`` inside ``group`` (>= 2 objects) or None."""
    if len(group) < 2:
        return None

    if extreme in ("largest", "smallest"):
        ordered = sorted(group, key=object_area, reverse=(extreme == "largest"))
        a, b = object_area(ordered[0]), object_area(ordered[1])
        ratio = (a / b) if extreme == "largest" else (b / a)
        return ordered[0] if ratio >= EXTREME_RATIO else None

    axis = 0 if extreme in ("leftmost", "rightmost") else 1
    reverse = extreme in ("rightmost", "bottommost")
    ordered = sorted(group, key=lambda o: o["center"][axis], reverse=reverse)
    gap = abs(ordered[0]["center"][axis] - ordered[1]["center"][axis])
    return ordered[0] if gap >= POS_MARGIN else None


def resolve_ref(ref: dict[str, Any], objs: list[Obj], filter_key: str) -> Obj | None:
    """Resolve a referent to one object.

    ``filter_key`` is the attribute the question does NOT ask about ("type" for
    colour questions, "color" for shape questions), so the answer is never given
    away by the referent.
    """
    by = ref.get("by")
    if by == "type" and filter_key == "type":
        return unique_by_type(objs, ref["type"])
    if by == "color" and filter_key == "color":
        return unique_by_color(objs, ref["color"])
    if by == "extreme":
        if filter_key not in ref:
            return None
        group = [o for o in objs if _lc(o[filter_key]) == ref[filter_key]]
        return resolve_extreme(group, ref["extreme"])
    return None


# ---------------------------------------------------------------------------
# render
# ---------------------------------------------------------------------------

_AXIS_PHRASE = {"left": "on the left", "right": "on the right", "top": "at the top", "bottom": "at the bottom"}


def _pair_phrase(p: dict[str, str]) -> str:
    return f"{p['color']} {p['type']}"


def render(spec: Spec) -> str:
    kind = spec["kind"]

    if kind == "count_total":
        return "How many shapes are in the image?"
    if kind == "count_type":
        return f"How many {spec['type']}s are present?"
    if kind == "count_combo":
        return f"How many {spec['color']} {spec['type']}s are present?"

    if kind == "color_of":
        ref = spec["ref"]
        if ref["by"] == "type":
            return f"What color is the {ref['type']}?"
        return f"What color is the {ref['extreme']} {ref['type']}?"

    if kind == "shape_of":
        ref = spec["ref"]
        if ref["by"] == "color":
            return f"What shape is the {ref['color']} object?"
        return f"What shape is the {ref['extreme']} {ref['color']} object?"

    if kind == "position":
        phrase = _AXIS_PHRASE[spec["axis"]]
        if spec["ask"] == "shape":
            return f"What shape is {phrase}?"
        return f"What color is the object {phrase}?"

    if kind == "size_cmp":
        return (
            f"Which is {spec['which']}, the {_pair_phrase(spec['a'])} "
            f"or the {_pair_phrase(spec['b'])}? Answer with the color."
        )

    if kind == "relation":
        word = "to the left of" if spec["rel"] == "left_of" else "above"
        return f"Is the {_pair_phrase(spec['a'])} {word} the {_pair_phrase(spec['b'])}?"

    if kind == "exists":
        return f"Is there a {spec['color']} {spec['type']} in the image?"

    raise ValueError(f"Unknown spec kind: {kind!r}")


# ---------------------------------------------------------------------------
# solve
# ---------------------------------------------------------------------------


def _relation(rel: str, a: Obj, b: Obj) -> str | None:
    lo, hi = (0, 2) if rel == "left_of" else (1, 3)  # bbox axis indices (min, max)
    if a["bbox"][hi] + REL_MARGIN <= b["bbox"][lo]:
        return "yes"
    if b["bbox"][hi] + REL_MARGIN <= a["bbox"][lo]:
        return "no"
    return None


def solve(spec: Spec, meta: dict[str, Any]) -> str | None:
    objs = objects_of(meta)
    kind = spec["kind"]

    if kind == "count_total":
        return str(len(objs))
    if kind == "count_type":
        return str(sum(1 for o in objs if _lc(o["type"]) == spec["type"]))
    if kind == "count_combo":
        return str(
            sum(1 for o in objs if _lc(o["type"]) == spec["type"] and _lc(o["color"]) == spec["color"])
        )

    if kind == "color_of":
        obj = resolve_ref(spec["ref"], objs, "type")
        return _lc(obj["color"]) if obj else None

    if kind == "shape_of":
        obj = resolve_ref(spec["ref"], objs, "color")
        return _lc(obj["type"]) if obj else None

    if kind == "position":
        extreme = {"left": "leftmost", "right": "rightmost", "top": "topmost", "bottom": "bottommost"}[spec["axis"]]
        obj = resolve_extreme(objs, extreme)
        if not obj:
            return None
        return _lc(obj["type"] if spec["ask"] == "shape" else obj["color"])

    if kind == "size_cmp":
        a = unique_by_pair(objs, spec["a"]["color"], spec["a"]["type"])
        b = unique_by_pair(objs, spec["b"]["color"], spec["b"]["type"])
        if not a or not b or a is b or _lc(a["color"]) == _lc(b["color"]):
            return None
        area_a, area_b = object_area(a), object_area(b)
        if max(area_a, area_b) / min(area_a, area_b) < CMP_RATIO:
            return None
        bigger, smaller = (a, b) if area_a > area_b else (b, a)
        winner = bigger if spec["which"] == "larger" else smaller
        return _lc(winner["color"])

    if kind == "relation":
        a = unique_by_pair(objs, spec["a"]["color"], spec["a"]["type"])
        b = unique_by_pair(objs, spec["b"]["color"], spec["b"]["type"])
        if not a or not b or a is b:
            return None
        return _relation(spec["rel"], a, b)

    if kind == "exists":
        present = any(_lc(o["type"]) == spec["type"] and _lc(o["color"]) == spec["color"] for o in objs)
        return "yes" if present else "no"

    raise ValueError(f"Unknown spec kind: {kind!r}")


# ---------------------------------------------------------------------------
# category / difficulty per kind
# ---------------------------------------------------------------------------

CATEGORY_OF_KIND = {
    "count_total": "counting",
    "count_type": "counting",
    "count_combo": "counting",
    "color_of": "color",
    "shape_of": "shape",
    "size_cmp": "size",
    "position": "spatial",
    "relation": "spatial",
    "exists": "existence",
}


def difficulty_of(spec: Spec) -> str:
    kind = spec["kind"]
    if kind in ("count_total", "count_type"):
        return "easy"
    if kind in ("color_of", "shape_of"):
        return "easy" if spec["ref"]["by"] in ("type", "color") else "medium"
    if kind in ("count_combo", "size_cmp", "position"):
        return "medium"
    return "hard"  # relation, exists
