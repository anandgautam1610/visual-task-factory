"""Evaluation runner: load questions, query models, keep EVERY outcome, resume safely.

Design rules (each one fixes a real problem found in the previous version):

* Every model is asked the same questions with the same protocol, image encoding,
  temperature, token limit and prompt (stored in each CSV row).
* A failed / empty / unparsable answer is KEPT as a row with ``status`` and
  ``error_message`` (never silently deleted) and counts as wrong in accuracy.
* ``raw_response`` is stored next to ``parsed_prediction`` so parser or metric bugs
  can be audited without spending API quota again.
* Re-runs upsert by ``(image_id, question_id, model)``: no duplicate rows.
  By default only MISSING keys run; ``retry_errors=True`` also re-runs rows whose
  status is not ``ok``.
"""

from __future__ import annotations

import csv
import json
import logging
import os
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

from dotenv import load_dotenv
from PIL import Image, ImageDraw

from evaluation.metrics import compute_summary_metrics, is_correct
from evaluation.model_api import (
    DEFAULT_MODELS,
    PROTOCOL_BATCHED,
    PROTOCOL_SINGLE,
    STATUS_EMPTY,
    STATUS_ERROR,
    STATUS_OK,
    STATUS_UNPARSED,
    BatchResult,
    ModelResult,
    clean_response,
    create_groq_client,
    create_key_pool,
    create_openrouter_client,
    discover_groq_models,
    discover_openrouter_models,
    discover_working_models,
    encode_png,
    get_secret,
    run_config,
)

logger = logging.getLogger(__name__)

ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_QUESTIONS_DIR = ROOT_DIR / "data" / "questions"
DEFAULT_IMAGES_DIR = ROOT_DIR / "data" / "images"
DEFAULT_RESULTS_DIR = ROOT_DIR / "data" / "results"

CSV_COLUMNS: list[str] = [
    "model", "image_id", "image_path", "question_id", "question", "category", "difficulty",
    "expected", "raw_response", "parsed_prediction", "status", "error_message", "correct",
    "protocol", "image_encoding", "temperature", "max_tokens", "prompt_version", "run_date",
]

IMAGE_EXTENSIONS: tuple[str, ...] = (".png", ".jpg", ".jpeg", ".webp", ".bmp")
Key = tuple[str, str, str]  # (image_id, question_id, model)


# ---------------------------------------------------------------------------
# dataset loading
# ---------------------------------------------------------------------------


def ensure_sample_data(
    questions_dir: Path = DEFAULT_QUESTIONS_DIR,
    images_dir: Path = DEFAULT_IMAGES_DIR,
) -> bool:
    """Create a tiny 2-question demo scene ONLY when ``questions_dir`` has no JSON files."""
    if questions_dir.exists() and any(questions_dir.glob("*.json")):
        return False

    questions_dir.mkdir(parents=True, exist_ok=True)
    images_dir.mkdir(parents=True, exist_ok=True)

    sample_image_path = images_dir / "SAMPLE_01.png"
    img = Image.new("RGB", (400, 400), color=(255, 255, 255))
    draw = ImageDraw.Draw(img)
    draw.ellipse((45, 125, 185, 265), fill=(220, 40, 40), outline=(160, 20, 20), width=3)
    draw.rectangle((220, 125, 360, 265), fill=(40, 90, 220), outline=(20, 50, 160), width=3)
    img.save(sample_image_path, format="PNG")

    payload = {
        "image_id": "SAMPLE_01",
        "image_path": sample_image_path.as_posix(),
        "questions": [
            {"question_id": "Q1", "category": "counting", "difficulty": "easy",
             "question": "How many shapes are in the image?", "answer": "2"},
            {"question_id": "Q2", "category": "color", "difficulty": "easy",
             "question": "What color is the square?", "answer": "blue"},
        ],
    }
    (questions_dir / "SAMPLE_01.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    logger.info("Generated demo sample data in %s", questions_dir)
    return True


def resolve_image_path(image_id: str, raw_image_path: str | None, images_dir: Path) -> Path:
    """Resolve an image path across explicit paths and ``images_dir`` fallbacks."""
    candidates: list[Path] = []
    if raw_image_path:
        explicit = Path(raw_image_path)
        candidates.append(explicit)
        if not explicit.is_absolute():
            candidates.append(ROOT_DIR / explicit)
            candidates.append(images_dir.parent / explicit)
        candidates.append(images_dir / explicit.name)
    for ext in IMAGE_EXTENSIONS:
        candidates.append(images_dir / f"{image_id}{ext}")
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    for match in sorted(images_dir.glob(f"{image_id}.*")):
        if match.is_file():
            return match
    raise FileNotFoundError(
        f"Image file not found for {image_id} (raw_image_path={raw_image_path!r}, images_dir={images_dir})"
    )


def _normalize_question_entry(q: dict[str, Any], index: int) -> dict[str, Any]:
    if "question" not in q or "answer" not in q:
        raise ValueError(f"Question entry missing 'question' or 'answer': {q}")
    return {
        "question_id": str(q.get("question_id") or f"Q{index}"),
        "category": str(q.get("category") or "unknown"),
        "difficulty": str(q.get("difficulty") or "unknown"),
        "question": str(q["question"]),
        "answer": str(q["answer"]),
    }


def _record(image_id: Any, image_path: Any, questions: list[Any]) -> dict[str, Any]:
    return {
        "image_id": str(image_id),
        "image_path": str(image_path or ""),
        "questions": [_normalize_question_entry(q, i + 1) for i, q in enumerate(questions) if isinstance(q, dict)],
    }


def _extract_records_from_payload(payload: Any, source_file: Path) -> list[dict[str, Any]]:
    """Normalize per-image dicts, combined lists, or keyed dicts into image records."""
    records: list[dict[str, Any]] = []

    if isinstance(payload, dict):
        if isinstance(payload.get("questions"), list):
            return [_record(payload.get("image_id") or source_file.stem, payload.get("image_path"), payload["questions"])]
        for container_key in ("records", "images", "dataset", "data", "items"):
            nested = payload.get(container_key)
            if isinstance(nested, (list, dict)):
                return _extract_records_from_payload(nested, source_file)
        for key, value in payload.items():
            if isinstance(value, dict) and isinstance(value.get("questions"), list):
                records.append(_record(value.get("image_id") or key, value.get("image_path"), value["questions"]))
            elif isinstance(value, list):
                records.append(_record(key, "", value))
        if records:
            return records

    if isinstance(payload, list):
        flat: dict[str, dict[str, Any]] = {}
        for item in payload:
            if not isinstance(item, dict):
                continue
            if isinstance(item.get("questions"), list):
                records.extend(_extract_records_from_payload(item, source_file))
            elif "question" in item and "answer" in item:
                img_id = str(item.get("image_id") or Path(str(item.get("image_path") or source_file.stem)).stem)
                group = flat.setdefault(img_id, {"image_id": img_id, "image_path": str(item.get("image_path") or ""), "questions": []})
                group["questions"].append(_normalize_question_entry(item, len(group["questions"]) + 1))
        records.extend(flat.values())
        return records

    raise ValueError(f"Unsupported question JSON schema in {source_file}")


def load_question_records(
    questions_dir: Path = DEFAULT_QUESTIONS_DIR,
    images_dir: Path = DEFAULT_IMAGES_DIR,
) -> list[dict[str, Any]]:
    """Load and validate all ``.json`` question files from ``questions_dir``."""
    records: list[dict[str, Any]] = []
    for file_path in sorted(questions_dir.glob("*.json")):
        try:
            extracted = _extract_records_from_payload(json.loads(file_path.read_text(encoding="utf-8")), file_path)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Skipping invalid question JSON %s: %s", file_path, exc)
            continue
        for rec in extracted:
            if not rec.get("questions"):
                continue
            resolved = resolve_image_path(rec["image_id"], rec.get("image_path"), images_dir)
            rec["resolved_image_path"] = resolved
            if not rec.get("image_path"):
                rec["image_path"] = resolved.as_posix()
            records.append(rec)
    records.sort(key=lambda r: (0 if str(r["image_id"]).startswith("SAMPLE") else 1, str(r["image_id"])))
    return records


def build_question_index(records: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Flat list of every dataset question (the denominator for coverage / accuracy)."""
    return [
        {"image_id": r["image_id"], "question_id": q["question_id"], "category": q["category"], "difficulty": q["difficulty"]}
        for r in records
        for q in r["questions"]
    ]


# ---------------------------------------------------------------------------
# results CSV (upsert-friendly)
# ---------------------------------------------------------------------------


def _qid_sort(qid: str) -> tuple[int, str]:
    digits = "".join(ch for ch in qid if ch.isdigit())
    return (int(digits) if digits else 0, qid)


def _row_key(row: dict[str, Any]) -> Key:
    return (str(row["image_id"]), str(row["question_id"]), str(row["model"]))


def _coerce_row(raw: dict[str, str]) -> dict[str, Any]:
    """Read one CSV row; also understands the legacy ``predicted`` column."""
    row: dict[str, Any] = {col: raw.get(col, "") or "" for col in CSV_COLUMNS}
    if "parsed_prediction" not in raw and "predicted" in raw:  # legacy file
        legacy = str(raw.get("predicted") or "")
        row["parsed_prediction"] = legacy
        row["raw_response"] = legacy
        bad = (not legacy.strip()) or legacy.upper().startswith("ERROR:")
        row["status"] = STATUS_ERROR if bad else STATUS_OK
    row["status"] = row["status"] or STATUS_OK
    row["correct"] = str(raw.get("correct", "")).strip().lower() == "true"
    return row


def load_results_csv(csv_path: Path) -> list[dict[str, Any]]:
    if not csv_path.is_file():
        return []
    with csv_path.open("r", newline="", encoding="utf-8") as fh:
        return [_coerce_row(raw) for raw in csv.DictReader(fh)]


def save_results_csv(rows: Sequence[dict[str, Any]], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    ordered = sorted(rows, key=lambda r: (str(r["model"]), str(r["image_id"]), _qid_sort(str(r["question_id"]))))
    with output_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=CSV_COLUMNS, extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        writer.writerows(ordered)


def save_summary_json(summary: dict[str, Any], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


def summarize_results(results_dir: Path, questions_dir: Path, images_dir: Path) -> dict[str, Any]:
    """Rebuild ``summary_metrics.json`` from the CSV alone (no API calls)."""
    records = load_question_records(questions_dir, images_dir)
    rows = load_results_csv(results_dir / "evaluation_results.csv")
    summary = compute_summary_metrics(rows, build_question_index(records))
    save_summary_json(summary, results_dir / "summary_metrics.json")
    return summary


def _check_config_consistency(rows: Sequence[dict[str, Any]], config: dict[str, Any]) -> None:
    """Refuse to mix protocols / encodings / prompts inside one results file."""
    for row in rows:
        if row.get("status") != STATUS_OK:
            continue
        for field in ("protocol", "image_encoding", "prompt_version"):
            if str(row.get(field, "")) != str(config[field]):
                raise ValueError(
                    f"results already contain rows with {field}={row.get(field)!r} but this run uses "
                    f"{field}={config[field]!r}. Mixing settings makes models incomparable: use a new "
                    f"--results-dir or delete the old results."
                )


# ---------------------------------------------------------------------------
# provider selection
# ---------------------------------------------------------------------------


def _resolve_provider(provider: str) -> str:
    normalized = provider.strip().lower()
    if normalized != "auto":
        return normalized
    if get_secret("GROQ_API_KEY"):
        return "groq"
    if get_secret("OPENROUTER_API_KEY"):
        return "openrouter"
    return "gemini"


def _build_backend(provider: str, models: Sequence[str] | None) -> tuple[Any, list[str]]:
    name = _resolve_provider(provider)
    if name == "groq":
        client = create_groq_client()
        return client, list(models) if models else discover_groq_models(client, max_models=1)
    if name == "openrouter":
        client = create_openrouter_client()
        return client, list(models) if models else discover_openrouter_models(client, max_models=1 if client.size <= 1 else 2)
    client = create_key_pool()
    return client, list(models) if models else discover_working_models(client)


# ---------------------------------------------------------------------------
# row building
# ---------------------------------------------------------------------------


def _make_row(
    model: str,
    record: dict[str, Any],
    q: dict[str, Any],
    *,
    raw_response: str,
    parsed: str,
    status: str,
    error_message: str,
    config: dict[str, Any],
    run_date: str,
) -> dict[str, Any]:
    return {
        "model": model,
        "image_id": record["image_id"],
        "image_path": record["image_path"],
        "question_id": q["question_id"],
        "question": q["question"],
        "category": q["category"],
        "difficulty": q["difficulty"],
        "expected": q["answer"],
        "raw_response": raw_response,
        "parsed_prediction": parsed,
        "status": status,
        "error_message": error_message,
        "correct": status == STATUS_OK and is_correct(expected=q["answer"], predicted=parsed),
        "run_date": run_date,
        **config,
    }


def _row_from_single(model: str, record: dict[str, Any], q: dict[str, Any], res: ModelResult, config: dict[str, Any], run_date: str) -> dict[str, Any]:
    return _make_row(model, record, q, raw_response=res.raw_response, parsed=res.parsed_prediction,
                     status=res.status, error_message=res.error_message, config=config, run_date=run_date)


def _rows_from_batch(model: str, record: dict[str, Any], questions: Sequence[dict[str, Any]], res: BatchResult, config: dict[str, Any], run_date: str) -> list[dict[str, Any]]:
    rows = []
    for q in questions:
        qid = str(q["question_id"])
        if res.status in (STATUS_ERROR, STATUS_EMPTY, STATUS_UNPARSED):
            status, parsed, err = res.status, "", res.error_message
        else:
            parsed = clean_response(res.predictions.get(qid, ""))
            if parsed:
                status, err = STATUS_OK, ""
            else:
                status, err = STATUS_UNPARSED, "no answer for this question_id in the JSON reply"
        rows.append(_make_row(model, record, q, raw_response=res.raw_response, parsed=parsed,
                              status=status, error_message=err, config=config, run_date=run_date))
    return rows


# ---------------------------------------------------------------------------
# main entry point
# ---------------------------------------------------------------------------


def run_evaluation(
    questions_dir: Path = DEFAULT_QUESTIONS_DIR,
    images_dir: Path = DEFAULT_IMAGES_DIR,
    results_dir: Path = DEFAULT_RESULTS_DIR,
    models: Sequence[str] | None = None,
    provider: str = "auto",
    delay_seconds: float = 1.5,
    max_workers: int = 1,
    max_images: int | None = None,
    batched: bool = True,
    retry_errors: bool = False,
    client: Any | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Evaluate every requested model on every scene; flush results after each scene.

    ``client`` may be any object with ``ask`` / ``ask_batch`` (tests inject a fake).
    ``max_images`` limits how many scenes are processed (smoke tests); the summary
    still uses the FULL dataset as its denominator.
    """
    ensure_sample_data(questions_dir=questions_dir, images_dir=images_dir)
    all_records = load_question_records(questions_dir=questions_dir, images_dir=images_dir)
    if not all_records:
        raise ValueError(f"No valid .json question records found in {questions_dir}")
    question_index = build_question_index(all_records)
    records = all_records[:max_images] if max_images and max_images > 0 else all_records

    protocol = PROTOCOL_BATCHED if batched else PROTOCOL_SINGLE
    config = run_config(protocol)
    run_date = datetime.now(timezone.utc).isoformat(timespec="seconds")

    csv_path = results_dir / "evaluation_results.csv"
    summary_path = results_dir / "summary_metrics.json"
    existing = load_results_csv(csv_path)
    _check_config_consistency(existing, config)
    rows_by_key: dict[Key, dict[str, Any]] = {_row_key(r): r for r in existing}  # upsert store

    if client is not None:
        backend = client
        active_models = list(models) if models else list(DEFAULT_MODELS)
    else:
        backend, active_models = _build_backend(provider, models)

    def needs_run(key: Key) -> bool:
        current = rows_by_key.get(key)
        if current is None:
            return True
        return retry_errors and current.get("status") != STATUS_OK

    def flush() -> dict[str, Any]:
        summary = compute_summary_metrics(list(rows_by_key.values()), question_index)
        save_results_csv(list(rows_by_key.values()), csv_path)
        save_summary_json(summary, summary_path)
        return summary

    total_scenes = len(records)
    for scene_idx, record in enumerate(records, start=1):
        image_id = str(record["image_id"])
        pending: dict[str, list[dict[str, Any]]] = {
            model: [q for q in record["questions"] if needs_run((image_id, str(q["question_id"]), model))]
            for model in active_models
        }
        if not any(pending.values()):
            logger.info("[%d/%d] Skipping %s (nothing pending).", scene_idx, total_scenes, image_id)
            continue

        with Image.open(record["resolved_image_path"]) as raw_img:
            image_png = encode_png(raw_img)

        new_rows: list[dict[str, Any]] = []
        for model in active_models:
            questions = pending[model]
            if not questions:
                continue
            logger.info("[%d/%d] %s | %s | %d question(s) | %s", scene_idx, total_scenes, image_id, model, len(questions), protocol)
            if batched:
                res = backend.ask_batch(model, image_png, questions, delay_seconds=delay_seconds)
                new_rows.extend(_rows_from_batch(model, record, questions, res, config, run_date))
            else:
                def _one(q: dict[str, Any], _model: str = model) -> dict[str, Any]:
                    r = backend.ask(_model, image_png, q["question"], delay_seconds=delay_seconds)
                    return _row_from_single(_model, record, q, r, config, run_date)

                workers = max(1, min(max_workers, len(questions)))
                if workers == 1:
                    new_rows.extend(_one(q) for q in questions)
                else:
                    with ThreadPoolExecutor(max_workers=workers) as pool:
                        new_rows.extend(pool.map(_one, questions))  # map keeps question order

        for row in new_rows:
            rows_by_key[_row_key(row)] = row  # upsert: a retry REPLACES the old row
        summary = flush()
        bad = sum(1 for r in new_rows if r["status"] != STATUS_OK)
        logger.info("[%d/%d] Flushed %s: %d new row(s), %d not ok.", scene_idx, total_scenes, image_id, len(new_rows), bad)

    summary = flush()
    non_ok = sum(1 for r in rows_by_key.values() if r["status"] != STATUS_OK)
    if non_ok:
        logger.warning("%d row(s) are not status=ok. Re-run with --retry-errors to try them again.", non_ok)
    return sorted(rows_by_key.values(), key=lambda r: (r["model"], r["image_id"], _qid_sort(str(r["question_id"])))), summary
