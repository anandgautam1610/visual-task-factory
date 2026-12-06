"""Dataset integrity checks (images <-> metadata).

``validate_dataset()`` returns a LIST OF ERROR STRINGS (empty list = all good), so it
works from pytest (``assert not errors``) and from the CLI:

    python tests/validate_dataset.py        # exit code 1 when anything is wrong
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageColor

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from image_generator.generator import (  # noqa: E402
    COLORS,
    GAP,
    HEIGHT,
    SHAPES,
    TOTAL_IMAGES,
    WIDTH,
    object_area,
    overlaps,
)

WHITE = (255, 255, 255)


def _count_components(mask: np.ndarray) -> int:
    """Number of 8-connected regions in a boolean mask (independent of the drawing code)."""
    ys, xs = np.nonzero(mask)
    remaining = set(zip(ys.tolist(), xs.tolist()))
    components = 0
    while remaining:
        components += 1
        stack = [remaining.pop()]
        while stack:
            y, x = stack.pop()
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    nb = (y + dy, x + dx)
                    if nb in remaining:
                        remaining.remove(nb)
                        stack.append(nb)
    return components


def validate_scene(json_path: Path, root: Path = ROOT) -> list[str]:
    """Check one metadata file against its image. Returns error strings."""
    image_id = json_path.stem
    errors: list[str] = []

    def fail(msg: str) -> None:
        errors.append(f"{image_id}: {msg}")

    try:
        data = json.loads(json_path.read_text(encoding="utf-8"))
    except Exception as exc:  # noqa: BLE001
        return [f"{image_id}: unreadable metadata JSON ({exc})"]

    if data.get("image_id") != image_id:
        fail(f"image_id {data.get('image_id')!r} does not match file name")
    if data.get("difficulty") not in ("easy", "medium", "hard"):
        fail(f"invalid difficulty {data.get('difficulty')!r}")
    if not isinstance(data.get("seed"), int):
        fail("seed must be an int")

    image_path = root / str(data.get("image_path", ""))
    if not image_path.is_file():
        return errors + [f"{image_id}: image missing at {data.get('image_path')!r}"]

    with Image.open(image_path) as opened:
        image = opened.convert("RGB")
    width, height = image.size
    if data.get("canvas_size") != [width, height]:
        fail(f"canvas_size {data.get('canvas_size')} != real image size {[width, height]}")
    if (width, height) != (WIDTH, HEIGHT):
        fail(f"image is {width}x{height}, expected {WIDTH}x{HEIGHT}")

    objects = data.get("objects") or []
    if not objects:
        fail("scene has no objects")

    seen_ids: set[int] = set()
    boxes: list[list[int]] = []
    for obj in objects:
        oid = obj.get("id")
        tag = f"object {oid}"
        if oid in seen_ids:
            fail(f"{tag}: duplicate id")
        seen_ids.add(oid)
        if obj.get("type") not in SHAPES:
            fail(f"{tag}: invalid shape {obj.get('type')!r}")
            continue
        if obj.get("color") not in COLORS:
            fail(f"{tag}: invalid color {obj.get('color')!r}")
            continue

        x1, y1, x2, y2 = obj["bbox"]
        size = obj["size"]
        if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
            fail(f"{tag}: bbox {obj['bbox']} outside the canvas")
        if x2 - x1 != size or y2 - y1 != size:
            fail(f"{tag}: bbox side != size {size}")
        cx, cy = obj["center"]
        if not (x1 <= cx < x2 and y1 <= cy < y2):
            fail(f"{tag}: center outside bbox")
        elif image.getpixel((cx, cy)) != ImageColor.getrgb(obj["color"]):
            fail(f"{tag}: pixel at center is {image.getpixel((cx, cy))}, expected {obj['color']}")
        for old in boxes:
            if overlaps(obj["bbox"], old):
                fail(f"{tag}: overlaps another object or gap < {GAP}px")
        boxes.append(obj["bbox"])

    # Whole-image consistency: no hidden or missing objects.
    pixels = np.asarray(image)
    for color in COLORS:
        rgb = ImageColor.getrgb(color)
        mask = np.all(pixels == rgb, axis=-1)
        expected_objs = [o for o in objects if o.get("color") == color and o.get("type") in SHAPES]
        expected_area = sum(object_area(o) for o in expected_objs)
        if int(mask.sum()) != expected_area:
            fail(f"{color}: {int(mask.sum())} px in image but metadata implies {expected_area} px")
        elif _count_components(mask) != len(expected_objs):
            fail(f"{color}: {_count_components(mask)} regions in image but {len(expected_objs)} objects in metadata")
    other = ~np.any([np.all(pixels == ImageColor.getrgb(c), axis=-1) for c in COLORS] + [np.all(pixels == WHITE, axis=-1)], axis=0)
    if other.any():
        fail(f"{int(other.sum())} pixels are neither white nor a known object colour")
    return errors


def validate_dataset(root: Path = ROOT, expected_images: int | None = TOTAL_IMAGES) -> list[str]:
    """Check every scene under ``root/data``. Returns error strings (empty = pass)."""
    image_dir = root / "data" / "images"
    meta_dir = root / "data" / "metadata"
    png_ids = {p.stem for p in image_dir.glob("IMG_*.png")}
    json_ids = {p.stem for p in meta_dir.glob("IMG_*.json")}

    errors: list[str] = []
    if expected_images is not None:
        if len(png_ids) != expected_images:
            errors.append(f"expected {expected_images} PNG images, found {len(png_ids)}")
        if len(json_ids) != expected_images:
            errors.append(f"expected {expected_images} metadata files, found {len(json_ids)}")
    if png_ids != json_ids:
        errors.append(f"image/metadata file names differ: {sorted(png_ids ^ json_ids)[:5]}")

    for json_path in sorted(meta_dir.glob("IMG_*.json")):
        errors.extend(validate_scene(json_path, root))
    return errors


def main() -> int:
    errors = validate_dataset()
    print(f"Checked scenes in {ROOT / 'data'}")
    if errors:
        print(f"\nVALIDATION FAILED ({len(errors)} problems)")
        for err in errors:
            print("-", err)
        return 1
    print("\nALL VALIDATION CHECKS PASSED!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
