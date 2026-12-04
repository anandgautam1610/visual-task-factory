"""Core evaluation runner: sample fallback, dataset loading, inference, and export."""

from __future__ import annotations

import csv
import json
import logging
from pathlib import Path
from typing import Any, Sequence

from PIL import Image, ImageDraw

from evaluation.metrics import compute_summary_metrics, is_correct
from evaluation.model_api import (
    ask_model,
    create_client,
    discover_working_models,
)

logger = logging.getLogger(__name__)

CSV_COLUMNS: list[str] = [
    "model",
    "image_id",
    "image_path",
    "question_id",
    "question",
    "category",
    "difficulty",
    "expected",
    "predicted",
    "correct",
]


def ensure_sample_data(
    questions_dir: Path = Path("data/questions"),
    images_dir: Path = Path("data/images"),
) -> bool:
    """Create 1 sample image and 1 sample question JSON if data/questions/ is empty.

    Returns True if sample files were generated, False otherwise.
    """
    if questions_dir.exists() and any(questions_dir.iterdir()):
        return False

    questions_dir.mkdir(parents=True, exist_ok=True)
    images_dir.mkdir(parents=True, exist_ok=True)

    sample_image_path = images_dir / "SAMPLE_01.png"
    sample_question_path = questions_dir / "SAMPLE_01.json"

    img = Image.new("RGB", (400, 400), color=(255, 255, 255))
    draw = ImageDraw.Draw(img)
    # Red circle on the left
    draw.ellipse((45, 125, 185, 265), fill=(220, 40, 40), outline=(160, 20, 20), width=3)
    # Blue square on the right
    draw.rectangle((220, 125, 360, 265), fill=(40, 90, 220), outline=(20, 50, 160), width=3)
    img.save(sample_image_path, format="PNG")

    sample_payload = {
        "image_id": "SAMPLE_01",
        "image_path": sample_image_path.as_posix(),
        "questions": [
            {
                "question_id": "Q1",
                "category": "counting",
                "difficulty": "easy",
                "question": "How many shapes are in the image?",
                "answer": "2",
            },
            {
                "question_id": "Q2",
                "category": "color",
                "difficulty": "easy",
                "question": "What color is the square?",
                "answer": "blue",
            },
        ],
    }
    sample_question_path.write_text(
        json.dumps(sample_payload, indent=2) + "\n",
        encoding="utf-8",
    )
    logger.info(
        "Generated sample data: %s and %s",
        sample_image_path.as_posix(),
        sample_question_path.as_posix(),
    )
    return True


def load_question_records(questions_dir: Path) -> list[dict[str, Any]]:
    """Load and validate all .json question files from questions_dir."""
    json_files = sorted(questions_dir.glob("*.json"))
    records: list[dict[str, Any]] = []
    for file_path in json_files:
        data = json.loads(file_path.read_text(encoding="utf-8"))
        if not isinstance(data, dict) or "questions" not in data:
            raise ValueError(f"Invalid question schema in {file_path}")
        records.append(data)
    return records


def _save_results_csv(rows: list[dict[str, Any]], output_path: Path) -> None:
    """Write row-level evaluation results to CSV."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


def _save_summary_json(summary: dict[str, Any], output_path: Path) -> None:
    """Write aggregated evaluation metrics to JSON."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(summary, indent=2) + "\n",
        encoding="utf-8",
    )


def run_evaluation(
    questions_dir: Path = Path("data/questions"),
    images_dir: Path = Path("data/images"),
    results_dir: Path = Path("data/results"),
    models: Sequence[str] | None = None,
    delay_seconds: float = 1.0,
    client: Any | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Run the full VQA evaluation pipeline and save CSV and JSON outputs."""
    ensure_sample_data(questions_dir=questions_dir, images_dir=images_dir)
    records = load_question_records(questions_dir=questions_dir)
    if not records:
        raise ValueError(f"No .json question files found in {questions_dir}")

    active_client = client if client is not None else create_client()
    active_models = (
        list(models) if models is not None else discover_working_models(active_client)
    )
    rows: list[dict[str, Any]] = []

    for record in records:
        image_id = str(record["image_id"])
        image_path_str = str(record["image_path"])
        image_path = Path(image_path_str)
        if not image_path.exists():
            raise FileNotFoundError(
                f"Image file not found for {image_id}: {image_path}"
            )

        with Image.open(image_path) as raw_img:
            image = raw_img.convert("RGB")

        for q in record.get("questions", []):
            question_id = str(q["question_id"])
            category = str(q["category"])
            difficulty = str(q["difficulty"])
            question_text = str(q["question"])
            expected = str(q["answer"])

            for model_name in active_models:
                # Pass ONLY the PIL.Image and question text — never metadata JSON.
                predicted = ask_model(
                    client=active_client,
                    model=model_name,
                    image=image,
                    question=question_text,
                    delay_seconds=delay_seconds,
                )
                correct = is_correct(expected=expected, predicted=predicted)

                rows.append(
                    {
                        "model": model_name,
                        "image_id": image_id,
                        "image_path": image_path_str,
                        "question_id": question_id,
                        "question": question_text,
                        "category": category,
                        "difficulty": difficulty,
                        "expected": expected,
                        "predicted": predicted,
                        "correct": correct,
                    }
                )

    summary = compute_summary_metrics(rows)
    _save_results_csv(rows, results_dir / "evaluation_results.csv")
    _save_summary_json(summary, results_dir / "summary_metrics.json")
    return rows, summary
