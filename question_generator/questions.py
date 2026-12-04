import json
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List

from validation import validate_and_clean_questions


def _unique_objects_by_color(objects: List[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    counts = Counter(obj["color"].lower() for obj in objects)
    return {obj["color"].lower(): obj for obj in objects if counts[obj["color"].lower()] == 1}


def _unique_objects_by_type(objects: List[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    counts = Counter(obj["type"].lower() for obj in objects)
    return {obj["type"].lower(): obj for obj in objects if counts[obj["type"].lower()] == 1}


def generate_questions_from_metadata(metadata: Dict[str, Any]) -> Dict[str, Any]:
    objects: List[Dict[str, Any]] = metadata.get("objects", [])
    image_id: str = metadata["image_id"]
    image_path: str = metadata["image_path"]
    raw_questions: List[Dict[str, Any]] = []

    if not objects:
        return validate_and_clean_questions(image_id, image_path, [])

    # 1. COUNTING (easy)
    raw_questions.append({
        "category": "counting",
        "difficulty": "easy",
        "question": "How many shapes are in the image?",
        "answer": str(len(objects)),
    })

    type_counts = Counter(obj["type"].lower() for obj in objects)
    for shape_type, count in sorted(type_counts.items()):
        plural = f"{shape_type}s" if count != 1 else shape_type
        verb = "are" if count != 1 else "is"
        raw_questions.append({
            "category": "counting",
            "difficulty": "easy",
            "question": f"How many {shape_type}s are present?",
            "answer": str(count),
        })

    combo_counts = Counter((obj["color"].lower(), obj["type"].lower()) for obj in objects)
    for (color, shape_type), count in sorted(combo_counts.items()):
        raw_questions.append({
            "category": "counting",
            "difficulty": "easy",
            "question": f"How many {color} {shape_type}s are present?",
            "answer": str(count),
        })

    # 2. COLOR & SHAPE IDENTIFICATION (easy - only when unambiguous)
    unique_by_type = _unique_objects_by_type(objects)
    for shape_type, obj in sorted(unique_by_type.items()):
        raw_questions.append({
            "category": "color",
            "difficulty": "easy",
            "question": f"What color is the {shape_type}?",
            "answer": obj["color"].lower(),
        })

    unique_by_color = _unique_objects_by_color(objects)
    for color, obj in sorted(unique_by_color.items()):
        raw_questions.append({
            "category": "shape",
            "difficulty": "easy",
            "question": f"What shape is the {color} object?",
            "answer": obj["type"].lower(),
        })

    # 3. SIZE COMPARISON (medium - only if strict largest/smallest exists)
    if len(objects) >= 2:
        sorted_by_size = sorted(objects, key=lambda o: o["size"])
        smallest, second_smallest = sorted_by_size[0], sorted_by_size[1]
        largest, second_largest = sorted_by_size[-1], sorted_by_size[-2]

        # Only ask if the largest object has a unique shape name and strictly largest size
        if largest["size"] > second_largest["size"] and type_counts[largest["type"].lower()] == 1:
            raw_questions.append({
                "category": "size",
                "difficulty": "medium",
                "question": "Which object is larger?",
                "answer": largest["type"].lower(),
            })

        if smallest["size"] < second_smallest["size"] and type_counts[smallest["type"].lower()] == 1:
            raw_questions.append({
                "category": "size",
                "difficulty": "medium",
                "question": "Which object is smaller?",
                "answer": smallest["type"].lower(),
            })

    # 4. SPATIAL RELATIONS (medium)
    if len(objects) >= 2:
        # Leftmost / Rightmost based on center X coordinate
        sorted_x = sorted(objects, key=lambda o: o["center"][0])
        leftmost, next_left = sorted_x[0], sorted_x[1]
        rightmost, prev_right = sorted_x[-1], sorted_x[-2]

        if leftmost["center"][0] < next_left["center"][0] - 10:
            raw_questions.append({
                "category": "spatial",
                "difficulty": "medium",
                "question": "What shape is on the left?",
                "answer": leftmost["type"].lower(),
            })
            raw_questions.append({
                "category": "spatial",
                "difficulty": "medium",
                "question": "What color is the object on the left?",
                "answer": leftmost["color"].lower(),
            })

        if rightmost["center"][0] > prev_right["center"][0] + 10:
            raw_questions.append({
                "category": "spatial",
                "difficulty": "medium",
                "question": "What shape is on the right?",
                "answer": rightmost["type"].lower(),
            })

        # Topmost / Bottommost based on center Y coordinate (0 is top)
        sorted_y = sorted(objects, key=lambda o: o["center"][1])
        topmost, next_top = sorted_y[0], sorted_y[1]
        bottommost, prev_bottom = sorted_y[-1], sorted_y[-2]

        if topmost["center"][1] < next_top["center"][1] - 10:
            raw_questions.append({
                "category": "spatial",
                "difficulty": "medium",
                "question": "What shape is at the top?",
                "answer": topmost["type"].lower(),
            })

        if bottommost["center"][1] > prev_bottom["center"][1] + 10:
            raw_questions.append({
                "category": "spatial",
                "difficulty": "medium",
                "question": "What shape is at the bottom?",
                "answer": bottommost["type"].lower(),
            })

    # 5. LOGICAL QUERIES (hard)
    if len(objects) >= 2:
        sorted_x = sorted(objects, key=lambda o: o["center"][0])
        for i in range(len(sorted_x) - 1):
            left_obj = sorted_x[i]
            right_obj = sorted_x[i + 1]
            # Ensure anchor object is uniquely identifiable by color+type
            if combo_counts[(left_obj["color"].lower(), left_obj["type"].lower())] == 1:
                if right_obj["center"][0] > left_obj["center"][0] + 10:
                    raw_questions.append({
                        "category": "logical",
                        "difficulty": "hard",
                        "question": f"What shape is to the right of the {left_obj['color'].lower()} {left_obj['type'].lower()}?",
                        "answer": right_obj["type"].lower(),
                    })

        # Negative existence check (hard)
        all_colors = ["red", "blue", "green", "yellow"]
        present_pairs = {(o["color"].lower(), o["type"].lower()) for o in objects}
        for c in all_colors:
            for s in type_counts.keys():
                if (c, s) not in present_pairs:
                    raw_questions.append({
                        "category": "logical",
                        "difficulty": "hard",
                        "question": f"Is there a {c} {s} in the image?",
                        "answer": "no",
                    })
                    break
            else:
                continue
            break

    return validate_and_clean_questions(image_id, image_path, raw_questions)


def process_all_metadata(
    metadata_dir: str = "data/metadata",
    output_dir: str = "data/questions",
    skip_sample: bool = False,
) -> None:
    meta_path = Path(metadata_dir)
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    json_files = sorted(meta_path.glob("*.json"))
    if not json_files:
        print(f"No metadata JSON files found in {metadata_dir}")
        return

    for file_path in json_files:
        if skip_sample and file_path.name == "SAMPLE_01.json":
            continue

        with open(file_path, "r", encoding="utf-8") as f:
            metadata = json.load(f)

        qa_dataset = generate_questions_from_metadata(metadata)
        target_file = out_path / f"{metadata['image_id']}.json"

        with open(target_file, "w", encoding="utf-8") as f:
            json.dump(qa_dataset, f, indent=2)

        print(f"Generated {len(qa_dataset['questions'])} questions -> {target_file}")


if __name__ == "__main__":
    process_all_metadata()