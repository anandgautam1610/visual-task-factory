"""Schema cleaning and dataset-level validation for generated questions.

All checks are pure functions that RETURN a list of error strings, so they can be
used from pytest (``assert not errors``) and from the CLI
(``python -m question_generator.validation``).
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

try:
    from question_generator.specs import CATEGORY_OF_KIND, render, solve
except ModuleNotFoundError:  # pragma: no cover - script usage fallback
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from question_generator.specs import CATEGORY_OF_KIND, render, solve

VALID_CATEGORIES = {"counting", "color", "shape", "size", "spatial", "existence"}
VALID_DIFFICULTIES = {"easy", "medium", "hard"}

CATEGORY_MIN_SHARE = 0.10
CATEGORY_MAX_SHARE = 0.30
YES_SHARE_RANGE = (0.45, 0.55)


def validate_and_clean_questions(
    image_id: str,
    image_path: str,
    raw_questions: list[dict[str, Any]],
) -> dict[str, Any]:
    """Drop empty/duplicate/invalid entries, lowercase answers, assign Q-ids."""
    seen_texts: set[str] = set()
    cleaned: list[dict[str, Any]] = []

    for item in raw_questions:
        q_text = str(item.get("question", "")).strip()
        answer = str(item.get("answer", "")).strip().lower()
        category = str(item.get("category", "")).strip().lower()
        difficulty = str(item.get("difficulty", "")).strip().lower()

        if not q_text or not answer:
            continue
        if q_text.lower() in seen_texts:
            continue
        if category not in VALID_CATEGORIES or difficulty not in VALID_DIFFICULTIES:
            continue

        seen_texts.add(q_text.lower())
        entry = {
            "question_id": f"Q{len(cleaned) + 1}",
            "category": category,
            "difficulty": difficulty,
            "question": q_text,
            "answer": answer,
        }
        if "spec" in item:
            entry["spec"] = item["spec"]
        cleaned.append(entry)

    return {"image_id": image_id, "image_path": image_path, "questions": cleaned}


# ---------------------------------------------------------------------------
# per-file checks
# ---------------------------------------------------------------------------


def validate_question_payload(payload: dict[str, Any], meta: dict[str, Any]) -> list[str]:
    """Recompute every answer from metadata and check it matches what is stored."""
    errors: list[str] = []
    image_id = str(payload.get("image_id"))

    if image_id != str(meta.get("image_id")):
        errors.append(f"{image_id}: image_id does not match metadata ({meta.get('image_id')})")

    seen_ids: set[str] = set()
    seen_text: set[str] = set()
    for q in payload.get("questions", []):
        qid = str(q.get("question_id"))
        where = f"{image_id} {qid}"

        if qid in seen_ids:
            errors.append(f"{where}: duplicate question_id")
        seen_ids.add(qid)

        text = str(q.get("question", ""))
        if text.lower() in seen_text:
            errors.append(f"{where}: duplicate question text {text!r}")
        seen_text.add(text.lower())

        if q.get("category") not in VALID_CATEGORIES:
            errors.append(f"{where}: invalid category {q.get('category')!r}")
        if q.get("difficulty") not in VALID_DIFFICULTIES:
            errors.append(f"{where}: invalid difficulty {q.get('difficulty')!r}")

        answer = str(q.get("answer", ""))
        if not answer or answer != answer.lower() or answer != answer.strip():
            errors.append(f"{where}: answer must be non-empty lowercase text, got {answer!r}")

        spec = q.get("spec")
        if not isinstance(spec, dict):
            errors.append(f"{where}: missing spec (cannot recompute answer)")
            continue
        try:
            if render(spec) != text:
                errors.append(f"{where}: text {text!r} does not match its spec ({render(spec)!r})")
            if CATEGORY_OF_KIND.get(spec["kind"]) != q.get("category"):
                errors.append(f"{where}: category {q.get('category')!r} does not match spec kind {spec['kind']!r}")
            solved = solve(spec, meta)
        except Exception as exc:  # noqa: BLE001
            errors.append(f"{where}: spec could not be solved ({exc})")
            continue
        if solved is None:
            errors.append(f"{where}: question is ambiguous in this scene ({text!r})")
        elif solved != answer:
            errors.append(f"{where}: stored answer {answer!r} != recomputed {solved!r} for {text!r}")

    return errors


# ---------------------------------------------------------------------------
# dataset-level checks
# ---------------------------------------------------------------------------


def check_distribution(questions: list[dict[str, Any]]) -> list[str]:
    """Category shares must be in [10%, 30%]; yes/no answers ~50/50."""
    errors: list[str] = []
    total = len(questions)
    if total == 0:
        return ["no questions found"]

    n_cat = len(VALID_CATEGORIES)
    if not (CATEGORY_MIN_SHARE * n_cat <= 1.0 <= CATEGORY_MAX_SHARE * n_cat):
        errors.append(
            f"category bounds [{CATEGORY_MIN_SHARE:.0%}, {CATEGORY_MAX_SHARE:.0%}] cannot hold "
            f"{n_cat} categories (need min*n <= 1 <= max*n)"
        )

    counts = Counter(q["category"] for q in questions)
    for category in sorted(VALID_CATEGORIES):
        share = counts.get(category, 0) / total
        if not (CATEGORY_MIN_SHARE <= share <= CATEGORY_MAX_SHARE):
            errors.append(
                f"category {category!r} has {share:.1%} of questions "
                f"(allowed {CATEGORY_MIN_SHARE:.0%}-{CATEGORY_MAX_SHARE:.0%})"
            )

    yes_no = [q["answer"] for q in questions if q["answer"] in ("yes", "no")]
    if yes_no:
        yes_share = yes_no.count("yes") / len(yes_no)
        lo, hi = YES_SHARE_RANGE
        if not (lo <= yes_share <= hi):
            errors.append(f"yes share is {yes_share:.1%} of {len(yes_no)} yes/no questions (allowed {lo:.0%}-{hi:.0%})")
    else:
        errors.append("dataset has no yes/no questions")
    return errors


def validate_dataset(questions_dir: Path, metadata_dir: Path) -> list[str]:
    errors: list[str] = []
    q_files = sorted(Path(questions_dir).glob("IMG_*.json"))
    m_files = sorted(Path(metadata_dir).glob("IMG_*.json"))
    if {p.stem for p in q_files} != {p.stem for p in m_files}:
        errors.append("question files and metadata files do not cover the same scenes")

    all_questions: list[dict[str, Any]] = []
    for q_path in q_files:
        m_path = Path(metadata_dir) / q_path.name
        if not m_path.is_file():
            continue
        payload = json.loads(q_path.read_text(encoding="utf-8"))
        meta = json.loads(m_path.read_text(encoding="utf-8"))
        errors.extend(validate_question_payload(payload, meta))
        all_questions.extend(payload.get("questions", []))

    errors.extend(check_distribution(all_questions))
    return errors


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    errors = validate_dataset(root / "data" / "questions", root / "data" / "metadata")
    if errors:
        print(f"QUESTION VALIDATION FAILED ({len(errors)} problems)")
        for err in errors[:50]:
            print("-", err)
        return 1
    print("ALL QUESTION CHECKS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
