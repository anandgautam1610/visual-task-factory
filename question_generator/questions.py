"""Metadata -> unambiguous VQA questions.

Run from the repository root (either form works):

    python -m question_generator.questions
    python question_generator/questions.py

Every question is built from a ``spec`` (see ``specs.py``) and only kept when
``solve(spec, metadata)`` yields a single well-defined answer. Sampling is
seeded per scene, so the output is fully deterministic.
"""

from __future__ import annotations

import itertools
import json
import random
import sys
import zlib
from pathlib import Path
from typing import Any

if __package__ in (None, ""):  # `python question_generator/questions.py`
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from image_generator.generator import COLORS, SHAPES
from question_generator.specs import (
    CATEGORY_OF_KIND,
    EXTREMES,
    POSITION_AXES,
    Spec,
    difficulty_of,
    objects_of,
    render,
    solve,
)
from question_generator.validation import (
    validate_and_clean_questions,
    validate_question_payload,
)

ROOT = Path(__file__).resolve().parents[1]

# Per-scene quotas (upper bounds; a scene may offer fewer valid candidates).
QUOTA = {
    "count_types": 2,
    "count_combos": 2,
    "color": 3,
    "shape": 3,
    "size": 3,
    "position": 2,
    "relation": 2,
    "exists_yes": 2,
    "exists_no": 2,
}


def _scene_rng(meta: dict[str, Any]) -> random.Random:
    seed = meta.get("seed")
    if seed is None:
        seed = zlib.crc32(str(meta["image_id"]).encode("utf-8"))
    return random.Random(int(seed) * 7919 + 13)


def _solvable(specs: list[Spec], meta: dict[str, Any]) -> list[Spec]:
    return [s for s in specs if solve(s, meta) is not None]


def _pair(obj: dict[str, Any]) -> dict[str, str]:
    return {"color": str(obj["color"]).lower(), "type": str(obj["type"]).lower()}


def _unique_pair_objects(objs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    counts: dict[tuple[str, str], int] = {}
    for o in objs:
        key = (str(o["color"]).lower(), str(o["type"]).lower())
        counts[key] = counts.get(key, 0) + 1
    return [o for o in objs if counts[(str(o["color"]).lower(), str(o["type"]).lower())] == 1]


# ---------------------------------------------------------------------------
# candidate enumeration (deterministic order)
# ---------------------------------------------------------------------------


def color_candidates(meta: dict[str, Any]) -> list[Spec]:
    specs: list[Spec] = []
    for shape in SHAPES:
        specs.append({"kind": "color_of", "ref": {"by": "type", "type": shape}})
        for extreme in EXTREMES:
            specs.append({"kind": "color_of", "ref": {"by": "extreme", "type": shape, "extreme": extreme}})
    return _solvable(specs, meta)


def shape_candidates(meta: dict[str, Any]) -> list[Spec]:
    specs: list[Spec] = []
    for color in COLORS:
        specs.append({"kind": "shape_of", "ref": {"by": "color", "color": color}})
        for extreme in EXTREMES:
            specs.append({"kind": "shape_of", "ref": {"by": "extreme", "color": color, "extreme": extreme}})
    return _solvable(specs, meta)


def size_candidates(meta: dict[str, Any]) -> list[Spec]:
    uniq = _unique_pair_objects(objects_of(meta))
    specs: list[Spec] = []
    for a, b in itertools.combinations(uniq, 2):
        for which in ("larger", "smaller"):
            specs.append({"kind": "size_cmp", "a": _pair(a), "b": _pair(b), "which": which})
    return _solvable(specs, meta)


def position_candidates(meta: dict[str, Any]) -> list[Spec]:
    specs = [
        {"kind": "position", "axis": axis, "ask": ask}
        for axis in POSITION_AXES
        for ask in ("shape", "color")
    ]
    return _solvable(specs, meta)


def relation_candidates(meta: dict[str, Any]) -> list[Spec]:
    uniq = _unique_pair_objects(objects_of(meta))
    specs: list[Spec] = []
    for a, b in itertools.combinations(uniq, 2):
        for rel in ("left_of", "above"):
            specs.append({"kind": "relation", "rel": rel, "a": _pair(a), "b": _pair(b)})
    return _solvable(specs, meta)


def existence_candidates(meta: dict[str, Any]) -> tuple[list[Spec], list[Spec]]:
    present = {(str(o["color"]).lower(), str(o["type"]).lower()) for o in objects_of(meta)}
    yes, no = [], []
    for color in COLORS:
        for shape in SHAPES:
            spec = {"kind": "exists", "color": color, "type": shape}
            (yes if (color, shape) in present else no).append(spec)
    return yes, no


# ---------------------------------------------------------------------------
# sampling
# ---------------------------------------------------------------------------


def _sample(rng: random.Random, items: list[Any], k: int) -> list[Any]:
    return rng.sample(items, min(k, len(items)))


def _orient_relation(spec: Spec, target: str, meta: dict[str, Any]) -> Spec:
    """Swap the two anchors when needed so the answer equals ``target`` (yes/no)."""
    if solve(spec, meta) == target:
        return spec
    return {**spec, "a": spec["b"], "b": spec["a"]}


def build_specs(meta: dict[str, Any]) -> list[Spec]:
    objs = objects_of(meta)
    if not objs:
        return []
    rng = _scene_rng(meta)
    specs: list[Spec] = [{"kind": "count_total"}]

    # counting: shape-type counts (zero is a valid, meaningful answer) + present colour/shape combos
    type_specs = [{"kind": "count_type", "type": s} for s in SHAPES]
    specs += _sample(rng, type_specs, QUOTA["count_types"])
    present_combos = sorted({(str(o["color"]).lower(), str(o["type"]).lower()) for o in objs})
    combo_specs = [{"kind": "count_combo", "color": c, "type": t} for c, t in present_combos]
    specs += _sample(rng, combo_specs, QUOTA["count_combos"])

    specs += _sample(rng, color_candidates(meta), QUOTA["color"])
    specs += _sample(rng, shape_candidates(meta), QUOTA["shape"])
    specs += _sample(rng, size_candidates(meta), QUOTA["size"])
    specs += _sample(rng, position_candidates(meta), QUOTA["position"])

    # relations: alternate yes/no targets so answers are balanced
    chosen = _sample(rng, relation_candidates(meta), QUOTA["relation"])
    first_target = "yes" if rng.random() < 0.5 else "no"
    other = "no" if first_target == "yes" else "yes"
    for i, spec in enumerate(chosen):
        specs.append(_orient_relation(spec, first_target if i % 2 == 0 else other, meta))

    # existence: equal numbers of present (yes) and absent (no) combinations
    yes_c, no_c = existence_candidates(meta)
    n = min(QUOTA["exists_yes"], QUOTA["exists_no"], len(yes_c), len(no_c))
    specs += _sample(rng, yes_c, n) + _sample(rng, no_c, n)
    return specs


def generate_questions_from_metadata(metadata: dict[str, Any]) -> dict[str, Any]:
    image_id: str = metadata["image_id"]
    image_path: str = metadata["image_path"]

    raw: list[dict[str, Any]] = []
    for spec in build_specs(metadata):
        answer = solve(spec, metadata)
        if answer is None:  # defensive: candidates are pre-filtered
            continue
        raw.append(
            {
                "category": CATEGORY_OF_KIND[spec["kind"]],
                "difficulty": difficulty_of(spec),
                "question": render(spec),
                "answer": answer,
                "spec": spec,
            }
        )
    return validate_and_clean_questions(image_id, image_path, raw)


def process_all_metadata(
    metadata_dir: str | Path = ROOT / "data" / "metadata",
    output_dir: str | Path = ROOT / "data" / "questions",
    verbose: bool = True,
) -> None:
    meta_path = Path(metadata_dir)
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    json_files = sorted(meta_path.glob("IMG_*.json"))
    if not json_files:
        print(f"No metadata JSON files found in {metadata_dir}")
        return

    scene_ids = set()
    for file_path in json_files:
        metadata = json.loads(file_path.read_text(encoding="utf-8"))
        qa = generate_questions_from_metadata(metadata)

        problems = validate_question_payload(qa, metadata)
        if problems:
            raise RuntimeError(f"Generated questions failed validation for {file_path.name}: {problems[:3]}")

        scene_ids.add(metadata["image_id"])
        with open(out_path / f"{metadata['image_id']}.json", "w", newline="\n", encoding="utf-8") as fh:
            json.dump(qa, fh, indent=2)
            fh.write("\n")
        if verbose:
            print(f"Generated {len(qa['questions'])} questions -> {out_path / (metadata['image_id'] + '.json')}")

    # Remove question files for scenes that no longer exist (e.g. the old SAMPLE_01).
    for stale in sorted(out_path.glob("*.json")):
        if stale.stem not in scene_ids:
            stale.unlink()
            if verbose:
                print(f"Removed stale question file: {stale.name}")


def main() -> None:
    process_all_metadata()


if __name__ == "__main__":
    main()
