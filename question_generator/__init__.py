from typing import Any, Dict, List


VALID_CATEGORIES = {"counting", "color", "shape", "size", "spatial", "logical"}
VALID_DIFFICULTIES = {"easy", "medium", "hard"}


def validate_and_clean_questions(
    image_id: str,
    image_path: str,
    raw_questions: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """
    Deduplicates questions, enforces lowercase canonical answers,
    and formats output to match Member 3's exact JSON schema.
    """
    seen_texts = set()
    cleaned_questions: List[Dict[str, Any]] = []

    for item in raw_questions:
        q_text = str(item.get("question", "")).strip()
        answer = str(item.get("answer", "")).strip().lower()
        category = str(item.get("category", "")).strip().lower()
        difficulty = str(item.get("difficulty", "")).strip().lower()

        # Skip empty, duplicate, or invalid schema entries
        if not q_text or not answer:
            continue
        if q_text.lower() in seen_texts:
            continue
        if category not in VALID_CATEGORIES or difficulty not in VALID_DIFFICULTIES:
            continue

        seen_texts.add(q_text.lower())
        q_num = len(cleaned_questions) + 1

        cleaned_questions.append({
            "question_id": f"Q{q_num}",
            "category": category,
            "difficulty": difficulty,
            "question": q_text,
            "answer": answer,
        })

    return {
        "image_id": image_id,
        "image_path": image_path,
        "questions": cleaned_questions,
    }