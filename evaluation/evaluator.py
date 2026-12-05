"""Core evaluation runner: sample fallback, dataset loading, concurrent inference, and export."""

from __future__ import annotations

import csv
import json
import logging
import os
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Sequence

from dotenv import load_dotenv
from PIL import Image, ImageDraw

from evaluation.metrics import compute_summary_metrics, is_correct, normalize_answer
from evaluation.model_api import (
    DEFAULT_MODELS,
    ask_model,
    ask_model_batch,
    create_groq_client,
    create_key_pool,
    create_openrouter_client,
    discover_groq_models,
    discover_openrouter_models,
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

IMAGE_EXTENSIONS: tuple[str, ...] = (".png", ".jpg", ".jpeg", ".webp", ".bmp")


def ensure_sample_data(
    questions_dir: Path = Path("data/questions"),
    images_dir: Path = Path("data/images"),
) -> bool:
    """Create 1 sample image and 1 sample question JSON if data/questions/ is empty.

    Returns True if sample files were generated, False otherwise.
    """
    if questions_dir.exists() and any(questions_dir.glob("*.json")):
        return False

    questions_dir.mkdir(parents=True, exist_ok=True)
    images_dir.mkdir(parents=True, exist_ok=True)

    sample_image_path = images_dir / "SAMPLE_01.png"
    sample_question_path = questions_dir / "SAMPLE_01.json"

    img = Image.new("RGB", (400, 400), color=(255, 255, 255))
    draw = ImageDraw.Draw(img)
    draw.ellipse((45, 125, 185, 265), fill=(220, 40, 40), outline=(160, 20, 20), width=3)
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


def resolve_image_path(
    image_id: str,
    raw_image_path: str | None,
    images_dir: Path,
) -> Path:
    """Resolve an image path across explicit paths and images_dir fallbacks."""
    candidates: list[Path] = []
    if raw_image_path:
        explicit = Path(raw_image_path)
        candidates.append(explicit)
        if not explicit.is_absolute():
            candidates.append(images_dir.parent / explicit)
        candidates.append(images_dir / explicit.name)

    for ext in IMAGE_EXTENSIONS:
        candidates.append(images_dir / f"{image_id}{ext}")

    for candidate in candidates:
        if candidate.is_file():
            return candidate

    matches = sorted(images_dir.glob(f"{image_id}.*"))
    for match in matches:
        if match.is_file():
            return match

    raise FileNotFoundError(
        f"Image file not found for {image_id} (raw_image_path={raw_image_path!r}, images_dir={images_dir})"
    )


def _normalize_question_entry(q: dict[str, Any], index: int) -> dict[str, Any]:
    """Validate and normalize a single question dictionary."""
    if "question" not in q or "answer" not in q:
        raise ValueError(f"Question entry missing 'question' or 'answer': {q}")
    return {
        "question_id": str(q.get("question_id") or f"Q{index}"),
        "category": str(q.get("category") or "unknown"),
        "difficulty": str(q.get("difficulty") or "unknown"),
        "question": str(q["question"]),
        "answer": str(q["answer"]),
    }


def _extract_records_from_payload(
    payload: Any,
    source_file: Path,
) -> list[dict[str, Any]]:
    """Normalize per-image dicts, combined lists, or keyed dicts into image records."""
    records: list[dict[str, Any]] = []

    if isinstance(payload, dict):
        if "questions" in payload and isinstance(payload["questions"], list):
            image_id = str(payload.get("image_id") or source_file.stem)
            questions = [
                _normalize_question_entry(q, idx + 1)
                for idx, q in enumerate(payload["questions"])
                if isinstance(q, dict)
            ]
            records.append(
                {
                    "image_id": image_id,
                    "image_path": str(payload.get("image_path") or ""),
                    "questions": questions,
                }
            )
            return records

        for container_key in ("records", "images", "dataset", "data", "items"):
            nested = payload.get(container_key)
            if isinstance(nested, (list, dict)):
                return _extract_records_from_payload(nested, source_file)

        # Mapping of image_id -> record dict or list of questions
        for key, value in payload.items():
            if isinstance(value, dict) and isinstance(value.get("questions"), list):
                questions = [
                    _normalize_question_entry(q, idx + 1)
                    for idx, q in enumerate(value["questions"])
                    if isinstance(q, dict)
                ]
                records.append(
                    {
                        "image_id": str(value.get("image_id") or key),
                        "image_path": str(value.get("image_path") or ""),
                        "questions": questions,
                    }
                )
            elif isinstance(value, list):
                questions = [
                    _normalize_question_entry(q, idx + 1)
                    for idx, q in enumerate(value)
                    if isinstance(q, dict)
                ]
                records.append(
                    {
                        "image_id": str(key),
                        "image_path": "",
                        "questions": questions,
                    }
                )
        if records:
            return records

    if isinstance(payload, list):
        # Either a list of image records OR a flat list of question entries
        flat_grouped: dict[str, dict[str, Any]] = {}
        for item in payload:
            if not isinstance(item, dict):
                continue
            if "questions" in item and isinstance(item["questions"], list):
                records.extend(_extract_records_from_payload(item, source_file))
            elif "question" in item and "answer" in item:
                img_id = str(
                    item.get("image_id")
                    or Path(str(item.get("image_path") or source_file.stem)).stem
                )
                group = flat_grouped.setdefault(
                    img_id,
                    {
                        "image_id": img_id,
                        "image_path": str(item.get("image_path") or ""),
                        "questions": [],
                    },
                )
                group["questions"].append(
                    _normalize_question_entry(item, len(group["questions"]) + 1)
                )
        records.extend(flat_grouped.values())
        return records

    raise ValueError(f"Unsupported question JSON schema in {source_file}")


def load_question_records(
    questions_dir: Path,
    images_dir: Path = Path("data/images"),
) -> list[dict[str, Any]]:
    """Load and validate all .json question files from questions_dir."""
    json_files = sorted(questions_dir.glob("*.json"))
    records: list[dict[str, Any]] = []
    for file_path in json_files:
        try:
            payload = json.loads(file_path.read_text(encoding="utf-8"))
            extracted = _extract_records_from_payload(payload, file_path)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Skipping invalid question JSON %s: %s", file_path, exc)
            continue

        for rec in extracted:
            if not rec.get("questions"):
                continue
            resolved_path = resolve_image_path(
                image_id=rec["image_id"],
                raw_image_path=rec.get("image_path"),
                images_dir=images_dir,
            )
            rec["resolved_image_path"] = resolved_path
            if not rec.get("image_path"):
                rec["image_path"] = resolved_path.as_posix()
            records.append(rec)

    records.sort(
        key=lambda r: (0 if str(r["image_id"]).startswith("SAMPLE") else 1, str(r["image_id"]))
    )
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


def _is_valid_prediction(predicted: Any) -> bool:
    """Return True if prediction is a real model response (not an ERROR:/429 string)."""
    text = str(predicted or "").strip()
    if not text:
        return False
    if text.upper().startswith("ERROR:") or "429" in text:
        return False
    return True


def _load_existing_checkpoint(
    csv_path: Path,
) -> tuple[list[dict[str, Any]], set[tuple[str, str, str]], dict[str, set[str]], int]:
    """Load existing CSV rows, dropping any legacy ERROR:/429 rows."""
    if not csv_path.is_file():
        return [], set(), defaultdict(set), 0

    valid_rows: list[dict[str, Any]] = []
    completed_keys: set[tuple[str, str, str]] = set()
    models_by_image: dict[str, set[str]] = defaultdict(set)
    removed_count = 0

    with csv_path.open("r", newline="", encoding="utf-8") as csv_file:
        reader = csv.DictReader(csv_file)
        for raw in reader:
            predicted = raw.get("predicted", "")
            if not _is_valid_prediction(predicted):
                removed_count += 1
                continue

            key = (
                str(raw.get("image_id") or ""),
                str(raw.get("question_id") or ""),
                str(raw.get("model") or ""),
            )
            if key in completed_keys:
                continue

            expected = str(raw.get("expected") or "")
            valid_rows.append(
                {
                    "model": key[2],
                    "image_id": key[0],
                    "image_path": str(raw.get("image_path") or ""),
                    "question_id": key[1],
                    "question": str(raw.get("question") or ""),
                    "category": str(raw.get("category") or "unknown"),
                    "difficulty": str(raw.get("difficulty") or "unknown"),
                    "expected": expected,
                    "predicted": str(predicted),
                    "correct": is_correct(expected=expected, predicted=predicted),
                }
            )
            completed_keys.add(key)
            models_by_image[key[0]].add(key[2])

    return valid_rows, completed_keys, models_by_image, removed_count


def _resolve_provider(provider: str) -> str:
    """Resolve 'auto' provider order: Groq first if GROQ_API_KEY is set, else OpenRouter/Gemini."""
    normalized = provider.strip().lower()
    if normalized != "auto":
        return normalized
    load_dotenv()
    if os.getenv("GROQ_API_KEY", "").strip():
        return "groq"
    if os.getenv("OPENROUTER_API_KEY", "").strip():
        return "openrouter"
    return "gemini"


def run_evaluation(
    questions_dir: Path = Path("data/questions"),
    images_dir: Path = Path("data/images"),
    results_dir: Path = Path("data/results"),
    models: Sequence[str] | None = None,
    provider: str = "auto",
    delay_seconds: float = 1.5,
    max_workers: int = 1,
    max_images: int | None = None,
    batched: bool = True,
    client: Any | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Run VQA evaluation across all scenes with resume checkpointing and auto-save."""
    ensure_sample_data(questions_dir=questions_dir, images_dir=images_dir)
    records = load_question_records(questions_dir=questions_dir, images_dir=images_dir)
    if max_images is not None and max_images > 0:
        records = records[:max_images]
    if not records:
        raise ValueError(f"No valid .json question records found in {questions_dir}")

    csv_path = results_dir / "evaluation_results.csv"
    summary_path = results_dir / "summary_metrics.json"
    all_rows, completed_keys, models_by_image, removed_errors = _load_existing_checkpoint(
        csv_path
    )
    if removed_errors > 0:
        summary = compute_summary_metrics(all_rows)
        _save_results_csv(all_rows, csv_path)
        _save_summary_json(summary, summary_path)
    if all_rows or removed_errors > 0:
        logger.info(
            "Checkpoint loaded: %d valid rows kept (%d images), %d ERROR/429 rows removed.",
            len(all_rows),
            len(models_by_image),
            removed_errors,
        )

    normalized_provider = _resolve_provider(provider)
    if client is not None:
        active_client = client
        active_models = (
            list(models) if models is not None else list(DEFAULT_MODELS)
        )
    elif normalized_provider == "groq":
        active_client = create_groq_client()
        active_models = (
            list(models)
            if models is not None
            else discover_groq_models(active_client, max_models=1)
        )
    elif normalized_provider == "openrouter":
        active_client = create_openrouter_client()
        max_or_models = 1 if active_client.size <= 1 else 2
        active_models = (
            list(models)
            if models is not None
            else discover_openrouter_models(active_client, max_models=max_or_models)
        )
    else:
        active_client = create_key_pool()
        active_models = (
            list(models)
            if models is not None
            else discover_working_models(active_client)
        )

    active_model_set = set(active_models)

    def _run_task(
        task: tuple[int, dict[str, Any], Image.Image, dict[str, Any], str],
    ) -> tuple[int, dict[str, Any]]:
        order_idx, record, base_image, q, model_name = task
        predicted = ask_model(
            client=active_client,
            model=model_name,
            image=base_image.copy(),
            question=q["question"],
            delay_seconds=delay_seconds,
        )
        correct = is_correct(expected=q["answer"], predicted=predicted)
        row = {
            "model": model_name,
            "image_id": record["image_id"],
            "image_path": record["image_path"],
            "question_id": q["question_id"],
            "question": q["question"],
            "category": q["category"],
            "difficulty": q["difficulty"],
            "expected": q["answer"],
            "predicted": predicted,
            "correct": correct,
        }
        return order_idx, row

    total_scenes = len(records)
    for scene_idx, record in enumerate(records, start=1):
        image_id = str(record["image_id"])
        existing_for_image = models_by_image.get(image_id, set())
        if existing_for_image and existing_for_image.isdisjoint(active_model_set):
            logger.info(
                "[%d/%d] Skipping %s (already evaluated on %s).",
                scene_idx,
                total_scenes,
                image_id,
                ", ".join(sorted(existing_for_image)),
            )
            continue

        pending_specs: list[tuple[dict[str, Any], str]] = []
        for q in record["questions"]:
            for model_name in active_models:
                key = (image_id, str(q["question_id"]), model_name)
                if key not in completed_keys:
                    pending_specs.append((q, model_name))

        if not pending_specs:
            logger.info(
                "[%d/%d] Skipping %s (all %d questions already evaluated).",
                scene_idx,
                total_scenes,
                image_id,
                len(record["questions"]),
            )
            continue

        resolved_path: Path = record["resolved_image_path"]
        with Image.open(resolved_path) as raw_img:
            base_image = raw_img.convert("RGB")
            base_image.load()

        ordered_scene_rows: list[dict[str, Any] | None] = []
        if batched:
            logger.info(
                "[%d/%d] Batched evaluation for %s (%d pending tasks across %d model(s))...",
                scene_idx,
                total_scenes,
                image_id,
                len(pending_specs),
                len(active_models),
            )
            for model_name in active_models:
                model_questions = [q for q, m in pending_specs if m == model_name]
                if not model_questions:
                    continue
                pred_map = ask_model_batch(
                    client=active_client,
                    model=model_name,
                    image=base_image.copy(),
                    questions=model_questions,
                    delay_seconds=delay_seconds,
                )
                for q in model_questions:
                    qid = str(q["question_id"])
                    predicted = pred_map.get(qid, "")
                    ordered_scene_rows.append(
                        {
                            "model": model_name,
                            "image_id": image_id,
                            "image_path": record["image_path"],
                            "question_id": qid,
                            "question": q["question"],
                            "category": q["category"],
                            "difficulty": q["difficulty"],
                            "expected": q["answer"],
                            "predicted": predicted,
                            "correct": is_correct(expected=q["answer"], predicted=predicted),
                        }
                    )
        else:
            tasks = [
                (idx, record, base_image, q, model_name)
                for idx, (q, model_name) in enumerate(pending_specs)
            ]
            worker_count = max(1, min(max_workers, len(tasks)))
            ordered_scene_rows = [None] * len(tasks)

            logger.info(
                "[%d/%d] Evaluating %s (%d pending tasks, %d workers)...",
                scene_idx,
                total_scenes,
                image_id,
                len(tasks),
                worker_count,
            )

            if worker_count == 1:
                for task in tasks:
                    idx, row = _run_task(task)
                    ordered_scene_rows[idx] = row
            else:
                with ThreadPoolExecutor(max_workers=worker_count) as executor:
                    futures = [executor.submit(_run_task, task) for task in tasks]
                    for future in as_completed(futures):
                        idx, row = future.result()
                        ordered_scene_rows[idx] = row

        saved_for_scene = 0
        skipped_errors = 0
        for row in ordered_scene_rows:
            if row is None:
                continue
            if not _is_valid_prediction(row["predicted"]):
                skipped_errors += 1
                logger.warning(
                    "Skipping error prediction for %s %s (%s): %s",
                    row["image_id"],
                    row["question_id"],
                    row["model"],
                    row["predicted"],
                )
                continue
            key = (row["image_id"], row["question_id"], row["model"])
            if key not in completed_keys:
                all_rows.append(row)
                completed_keys.add(key)
                models_by_image[row["image_id"]].add(row["model"])
                saved_for_scene += 1

        summary = compute_summary_metrics(all_rows)
        _save_results_csv(all_rows, csv_path)
        _save_summary_json(summary, summary_path)
        logger.info(
            "[%d/%d] Flushed %s: +%d valid rows (skipped %d errors). Total CSV rows: %d",
            scene_idx,
            total_scenes,
            image_id,
            saved_for_scene,
            skipped_errors,
            len(all_rows),
        )

    summary = compute_summary_metrics(all_rows)
    _save_results_csv(all_rows, csv_path)
    _save_summary_json(summary, summary_path)
    return all_rows, summary
