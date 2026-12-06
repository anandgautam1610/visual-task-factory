"""Deterministic 2D scene generator.

Every scene is produced from its own ``random.Random(seed)`` instance (never the
global ``random`` state), so skipping or reordering scenes cannot change any
other scene. Objects are separated by at least ``GAP`` pixels, so nothing is
ever occluded: geometric area == visible area for every object.

Run from the repository root:

    python image_generator/generator.py
"""

from __future__ import annotations

import json
import random
from functools import lru_cache
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw

# ---------------------------------
# 1. PROJECT CONFIGURATION
# ---------------------------------

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_DIR = ROOT / "data"

WIDTH = 512
HEIGHT = 512
TOTAL_IMAGES = 50
BASE_SEED = 42
GAP = 10

COLORS = ["red", "blue", "green", "yellow", "orange", "purple"]
SHAPES = ["circle", "square", "triangle"]

DIFFICULTY = {
    "easy": {"count": (3, 5), "size": (45, 75)},
    "medium": {"count": (6, 8), "size": (35, 60)},
    "hard": {"count": (9, 12), "size": (25, 50)},
}


# ---------------------------------
# 2. GEOMETRY
# ---------------------------------


def draw_shape(draw: ImageDraw.ImageDraw, shape: str, fill: Any, bbox: list[int]) -> None:
    """Draw one shape inside ``bbox`` (Pillow endpoints are inclusive)."""
    x1, y1, x2, y2 = bbox
    right = x2 - 1
    bottom = y2 - 1

    if shape == "circle":
        draw.ellipse((x1, y1, right, bottom), fill=fill)
    elif shape == "square":
        draw.rectangle((x1, y1, right, bottom), fill=fill)
    elif shape == "triangle":
        draw.polygon(
            [((x1 + right) // 2, y1), (x1, bottom), (right, bottom)],
            fill=fill,
        )
    else:
        raise ValueError(f"Unknown shape: {shape!r}")


@lru_cache(maxsize=None)
def shape_area(shape: str, size: int) -> int:
    """Exact rendered pixel area of a shape whose bbox side is ``size``.

    Computed by rasterising with the same drawing code used for the scenes, so
    "larger/smaller" questions follow what is actually visible (a circle and a
    triangle with the same bbox are NOT the same size).
    """
    mask = Image.new("L", (size, size), 0)
    draw_shape(ImageDraw.Draw(mask), shape, 255, [0, 0, size, size])
    return int(mask.histogram()[255])


def object_area(obj: dict[str, Any]) -> int:
    return shape_area(str(obj["type"]), int(obj["size"]))


def overlaps(box1: list[int], box2: list[int]) -> bool:
    x1, y1, x2, y2 = box1
    a1, b1, a2, b2 = box2
    return not (
        x2 + GAP <= a1 or a2 + GAP <= x1 or y2 + GAP <= b1 or b2 + GAP <= y1
    )


# ---------------------------------
# 3. GENERATE RANDOM OBJECTS
# ---------------------------------


def generate_objects(rng: random.Random, difficulty: str) -> list[dict[str, Any]]:
    settings = DIFFICULTY[difficulty]
    count = rng.randint(*settings["count"])

    objects: list[dict[str, Any]] = []
    boxes: list[list[int]] = []

    for obj_id in range(1, count + 1):
        shape = rng.choice(SHAPES)
        color = rng.choice(COLORS)
        size = rng.randint(*settings["size"])

        placed = False
        for _attempt in range(300):
            x = rng.randint(10, WIDTH - size - 10)
            y = rng.randint(10, HEIGHT - size - 10)
            bbox = [x, y, x + size, y + size]

            if any(overlaps(bbox, old) for old in boxes):
                continue

            if shape == "triangle":
                center = [x + (size - 1) // 2, y + (2 * (size - 1)) // 3]
            else:
                center = [x + (size - 1) // 2, y + (size - 1) // 2]

            objects.append(
                {
                    "id": obj_id,
                    "type": shape,
                    "color": color,
                    "center": center,
                    "size": size,
                    "bbox": bbox,
                }
            )
            boxes.append(bbox)
            placed = True
            break

        if not placed:
            raise RuntimeError(
                f"Could not place object {obj_id}. Try reducing the object count or size."
            )

    return objects


def validate_objects(objects: list[dict[str, Any]]) -> None:
    boxes: list[list[int]] = []
    for obj in objects:
        x1, y1, x2, y2 = obj["bbox"]
        assert 0 <= x1 < x2 <= WIDTH
        assert 0 <= y1 < y2 <= HEIGHT
        assert obj["type"] in SHAPES
        assert obj["color"] in COLORS
        assert len(obj["center"]) == 2
        assert x1 <= obj["center"][0] < x2
        assert y1 <= obj["center"][1] < y2
        for previous_box in boxes:
            assert not overlaps(obj["bbox"], previous_box), "Overlapping objects detected!"
        boxes.append(obj["bbox"])


# ---------------------------------
# 4. SCENES
# ---------------------------------


def scene_difficulty(index: int) -> str:
    return ["easy", "medium", "hard"][(index - 1) % 3]


def generate_scene(index: int) -> tuple[Image.Image, dict[str, Any]]:
    """Build one scene (pure function: no files are read or written)."""
    image_id = f"IMG_{index:03d}"
    seed = BASE_SEED + index
    rng = random.Random(seed)  # isolated per scene
    difficulty = scene_difficulty(index)

    objects = generate_objects(rng, difficulty)
    validate_objects(objects)

    img = Image.new("RGB", (WIDTH, HEIGHT), "white")
    draw = ImageDraw.Draw(img)
    for obj in objects:
        draw_shape(draw, obj["type"], obj["color"], obj["bbox"])

    metadata = {
        "image_id": image_id,
        "image_path": f"data/images/{image_id}.png",
        "seed": seed,
        "difficulty": difficulty,
        "canvas_size": [WIDTH, HEIGHT],
        "objects": objects,
    }
    return img, metadata


def write_scene(index: int, data_dir: Path) -> dict[str, Any]:
    """Generate one scene and write PNG + metadata JSON under ``data_dir``."""
    image_dir = data_dir / "images"
    metadata_dir = data_dir / "metadata"
    image_dir.mkdir(parents=True, exist_ok=True)
    metadata_dir.mkdir(parents=True, exist_ok=True)

    img, metadata = generate_scene(index)
    image_id = metadata["image_id"]
    img.save(image_dir / f"{image_id}.png")

    # newline="\n" + utf-8: identical bytes on Windows and Linux.
    with open(metadata_dir / f"{image_id}.json", "w", newline="\n", encoding="utf-8") as fh:
        json.dump(metadata, fh, indent=4)
    return metadata


def generate_all(
    data_dir: Path = DEFAULT_DATA_DIR,
    total: int = TOTAL_IMAGES,
    verbose: bool = True,
) -> list[dict[str, Any]]:
    scenes = []
    for i in range(1, total + 1):
        meta = write_scene(i, data_dir)
        scenes.append(meta)
        if verbose:
            print(f"{meta['image_id']} generated | {meta['difficulty']} | {len(meta['objects'])} objects")
    if verbose:
        print("\nAll images generated successfully!")
        print(f"Total images: {total}")
    return scenes


def main(data_dir: Path | None = None) -> None:
    generate_all(data_dir=Path(data_dir) if data_dir else DEFAULT_DATA_DIR)


if __name__ == "__main__":
    main()
