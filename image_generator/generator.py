
import json
import random
from pathlib import Path
from PIL import Image, ImageDraw

# ---------------------------------
# 1. PROJECT CONFIGURATION
# ---------------------------------

ROOT = Path(__file__).resolve().parents[1]

IMAGE_FOLDER = ROOT / "data" / "images"
METADATA_FOLDER = ROOT / "data" / "metadata"

IMAGE_FOLDER.mkdir(parents=True, exist_ok=True)
METADATA_FOLDER.mkdir(parents=True, exist_ok=True)

WIDTH = 512
HEIGHT = 512
TOTAL_IMAGES = 50
BASE_SEED = 42
GAP = 10

COLORS = [
    "red", "blue", "green",
    "yellow", "orange", "purple"
]

SHAPES = ["circle", "square", "triangle"]

DIFFICULTY = {
    "easy": {"count": (3, 5), "size": (45, 75)},
    "medium": {"count": (6, 8), "size": (35, 60)},
    "hard": {"count": (9, 12), "size": (25, 50)}
}


# ---------------------------------
# 2. COLLISION DETECTION
# ---------------------------------

def overlaps(box1, box2):

    x1, y1, x2, y2 = box1
    a1, b1, a2, b2 = box2

    return not (
        x2 + GAP <= a1 or
        a2 + GAP <= x1 or
        y2 + GAP <= b1 or
        b2 + GAP <= y1
    )


# ---------------------------------
# 3. GENERATE RANDOM OBJECTS
# ---------------------------------

def generate_objects(rng, difficulty):

    settings = DIFFICULTY[difficulty]

    count = rng.randint(*settings["count"])

    objects = []
    boxes = []

    for obj_id in range(1, count + 1):

        shape = rng.choice(SHAPES)
        color = rng.choice(COLORS)
        size = rng.randint(*settings["size"])

        placed = False

        for attempt in range(300):

            x = rng.randint(10, WIDTH - size - 10)
            y = rng.randint(10, HEIGHT - size - 10)

            bbox = [x, y, x + size, y + size]

            # Check whether this object overlaps
            # with an already placed object.
            if any(overlaps(bbox, old) for old in boxes):
                continue

            if shape == "triangle":
                center = [
                    x + (size - 1) // 2,
                    y + (2 * (size - 1)) // 3
                ]
            else:
                center = [
                    x + (size - 1) // 2,
                    y + (size - 1) // 2
                ]

            obj = {
                "id": obj_id,
                "type": shape,
                "color": color,
                "center": center,
                "size": size,
                "bbox": bbox
            }

            objects.append(obj)
            boxes.append(bbox)

            placed = True
            break

        if not placed:
            raise RuntimeError(
                f"Could not place object {obj_id}. "
                "Try reducing the object count or size."
            )

    return objects


# ---------------------------------
# 4. DRAW OBJECTS
# ---------------------------------

def draw_objects(draw, objects):

    for obj in objects:

        x1, y1, x2, y2 = obj["bbox"]

        # Pillow uses inclusive drawing endpoints.
        right = x2 - 1
        bottom = y2 - 1

        if obj["type"] == "circle":

            draw.ellipse(
                (x1, y1, right, bottom),
                fill=obj["color"]
            )

        elif obj["type"] == "square":

            draw.rectangle(
                (x1, y1, right, bottom),
                fill=obj["color"]
            )

        elif obj["type"] == "triangle":

            draw.polygon(
                [
                    ((x1 + right) // 2, y1),
                    (x1, bottom),
                    (right, bottom)
                ],
                fill=obj["color"]
            )


# ---------------------------------
# 5. VALIDATE METADATA
# ---------------------------------

def validate_objects(objects):

    boxes = []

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
            assert not overlaps(
                obj["bbox"], previous_box
            ), "Overlapping objects detected!"

        boxes.append(obj["bbox"])


# ---------------------------------
# 6. GENERATE IMAGE AND JSON
# ---------------------------------

def generate_image(index):

    image_id = f"IMG_{index:03d}"

    # Each image gets its own reproducible seed.
    seed = BASE_SEED + index

    rng = random.Random(seed)

    difficulty = ["easy", "medium", "hard"][
        (index - 1) % 3
    ]

    # Generate object data first.
    objects = generate_objects(rng, difficulty)

    validate_objects(objects)

    # Create image.
    img = Image.new(
        "RGB", (WIDTH, HEIGHT), "white"
    )

    draw = ImageDraw.Draw(img)

    draw_objects(draw, objects)

    # Save PNG.
    image_path = IMAGE_FOLDER / f"{image_id}.png"
    img.save(image_path)

    # Create metadata.
    metadata = {
        "image_id": image_id,
        "image_path": f"data/images/{image_id}.png",
        "seed": seed,
        "difficulty": difficulty,
        "canvas_size": [WIDTH, HEIGHT],
        "objects": objects
    }

    # Save JSON.
    json_path = METADATA_FOLDER / f"{image_id}.json"

    with open(json_path, "w") as file:
        json.dump(metadata, file, indent=4)

    print(
        f"{image_id} generated | "
        f"{difficulty} | "
        f"{len(objects)} objects"
    )


# ---------------------------------
# 7. MAIN PROGRAM
# ---------------------------------

if __name__ == "__main__":

    for i in range(1, TOTAL_IMAGES + 1):
        generate_image(i)

    print("\nAll images generated successfully!")
    print(f"Total images: {TOTAL_IMAGES}")
