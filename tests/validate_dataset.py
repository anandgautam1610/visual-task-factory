
import json
from pathlib import Path
from PIL import Image, ImageColor

ROOT = Path(__file__).resolve().parents[1]

IMAGE_DIR = ROOT / "data" / "images"
METADATA_DIR = ROOT / "data" / "metadata"

EXPECTED_IMAGES = 50
GAP = 10

errors = []


def overlaps(box1, box2):

    x1, y1, x2, y2 = box1
    a1, b1, a2, b2 = box2

    return not (
        x2 + GAP <= a1 or
        a2 + GAP <= x1 or
        y2 + GAP <= b1 or
        b2 + GAP <= y1
    )


def validate_file(json_path):

    image_id = json_path.stem

    try:
        with open(json_path) as f:
            data = json.load(f)

        assert data["image_id"] == image_id

        image_path = ROOT / data["image_path"]

        assert image_path.exists(), "Image missing"

        image = Image.open(image_path).convert("RGB")

        width, height = image.size

        assert data["canvas_size"] == [width, height]
        assert width == 512 and height == 512

        assert data["difficulty"] in [
            "easy", "medium", "hard"
        ]

        assert isinstance(data["seed"], int)

        objects = data["objects"]

        assert len(objects) > 0

        boxes = []
        ids = set()

        for obj in objects:

            obj_id = obj["id"]
            shape = obj["type"]
            color = obj["color"]

            center = obj["center"]
            size = obj["size"]
            bbox = obj["bbox"]

            assert obj_id not in ids, "Duplicate object ID"
            ids.add(obj_id)

            assert shape in [
                "circle", "square", "triangle"
            ]

            assert size > 0
            assert len(center) == 2
            assert len(bbox) == 4

            x1, y1, x2, y2 = bbox

            assert 0 <= x1 < x2 <= width
            assert 0 <= y1 < y2 <= height

            assert x2 - x1 == size
            assert y2 - y1 == size

            cx, cy = center

            assert x1 <= cx < x2
            assert y1 <= cy < y2

            # Check that the recorded centre
            # has the expected rendered colour.
            actual = image.getpixel((cx, cy))
            expected = ImageColor.getrgb(color)

            assert actual == expected, (
                f"Pixel mismatch in object {obj_id}"
            )

            # Check object separation.
            for old_box in boxes:
                assert not overlaps(
                    bbox, old_box
                ), "Objects overlap or gap is too small"

            boxes.append(bbox)

        image.close()

        print(f"PASS: {image_id}")
        return True

    except Exception as e:

        errors.append(f"{image_id}: {e}")
        print(f"FAIL: {image_id}: {e}")
        return False


def main():

    png_files = {
        p.stem for p in IMAGE_DIR.glob("*.png")
    }

    json_files = {
        p.stem for p in METADATA_DIR.glob("*.json")
    }

    if len(png_files) != EXPECTED_IMAGES:
        errors.append("Incorrect number of PNG images")

    if len(json_files) != EXPECTED_IMAGES:
        errors.append("Incorrect number of JSON files")

    if png_files != json_files:
        errors.append("PNG and JSON filenames do not match")

    for json_path in sorted(
        METADATA_DIR.glob("*.json")
    ):
        validate_file(json_path)

    print("\n========== VALIDATION REPORT ==========")
    print("PNG count:", len(png_files))
    print("JSON count:", len(json_files))

    if errors:
        print("\nVALIDATION FAILED")
        for error in errors:
            print("-", error)
    else:
        print("\nALL VALIDATION CHECKS PASSED!")


if __name__ == "__main__":
    main()
