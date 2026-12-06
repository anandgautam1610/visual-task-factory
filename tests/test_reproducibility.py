"""Regenerating from the seeds must give the same dataset (compared by CONTENT, not bytes).

Byte hashes differ across OS / Pillow versions / line endings even when the data is
identical, so images are compared pixel by pixel (RGBA) and JSON files after parsing.
"""

import json
import random
import sys
from pathlib import Path

from PIL import Image, ImageChops

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))  # allows `python tests/test_reproducibility.py`

from image_generator.generator import generate_all, generate_scene
from question_generator.questions import generate_questions_from_metadata, process_all_metadata


def same_image(a: Path, b: Path) -> bool:
    with Image.open(a) as ia, Image.open(b) as ib:
        if ia.size != ib.size:
            return False
        return ImageChops.difference(ia.convert("RGBA"), ib.convert("RGBA")).getbbox() is None


def same_json(a: Path, b: Path) -> bool:
    return json.loads(a.read_text(encoding="utf-8")) == json.loads(b.read_text(encoding="utf-8"))


def compare_with_shipped(generated_root: Path) -> list[str]:
    """Return a description of every shipped file that differs from a fresh regeneration."""
    errors: list[str] = []
    for kind, pattern, same in (
        ("images", "IMG_*.png", same_image),
        ("metadata", "IMG_*.json", same_json),
        ("questions", "IMG_*.json", same_json),
    ):
        shipped = {p.name for p in (ROOT / "data" / kind).glob(pattern)}
        fresh = {p.name for p in (generated_root / kind).glob(pattern)}
        if shipped != fresh:
            errors.append(f"{kind}: file sets differ {sorted(shipped ^ fresh)[:5]}")
        for name in sorted(shipped & fresh):
            if not same(ROOT / "data" / kind / name, generated_root / kind / name):
                errors.append(f"{kind}/{name} differs from regeneration")
    return errors


def test_regeneration_matches_shipped_images_metadata_and_questions(tmp_path):
    generate_all(tmp_path, verbose=False)
    process_all_metadata(tmp_path / "metadata", tmp_path / "questions", verbose=False)
    errors = compare_with_shipped(tmp_path)
    assert not errors, "\n".join(errors[:20])


def test_scene_does_not_depend_on_other_scenes_or_global_random_state():
    random.seed(123)
    state = random.getstate()
    _, meta_a = generate_scene(7)
    generate_scene(3)  # generating another scene in between must not matter
    _, meta_b = generate_scene(7)
    assert meta_a == meta_b
    assert random.getstate() == state, "generator touched the global random state"


def test_questions_are_deterministic():
    meta = generate_scene(11)[1]
    first = generate_questions_from_metadata(meta)
    random.seed(999)  # global random state must not matter either
    second = generate_questions_from_metadata(meta)
    assert first == second


if __name__ == "__main__":
    import tempfile

    tmp = Path(tempfile.mkdtemp())
    generate_all(tmp, verbose=False)
    process_all_metadata(tmp / "metadata", tmp / "questions", verbose=False)
    problems = compare_with_shipped(tmp)
    print("REPRODUCIBILITY TEST FAILED!" if problems else "REPRODUCIBILITY TEST PASSED!")
    for line in problems:
        print("-", line)
    sys.exit(1 if problems else 0)
