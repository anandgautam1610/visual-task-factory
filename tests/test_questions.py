import sys
import unittest
from pathlib import Path

# Ensure question_generator can be imported cleanly
ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR / "question_generator"))

from questions import generate_questions_from_metadata
from validation import validate_and_clean_questions


class TestQuestionEngine(unittest.TestCase):
    def test_standard_two_object_scene(self):
        metadata = {
            "image_id": "TEST_01",
            "image_path": "data/images/TEST_01.png",
            "objects": [
                {"id": 1, "type": "circle", "color": "red", "center": [120, 200], "size": 80},
                {"id": 2, "type": "square", "color": "blue", "center": [280, 200], "size": 110},
            ],
        }
        result = generate_questions_from_metadata(metadata)

        # Top-level schema check
        self.assertEqual(result["image_id"], "TEST_01")
        self.assertEqual(result["image_path"], "data/images/TEST_01.png")
        self.assertGreater(len(result["questions"]), 0)

        # Question-level schema & lowercase answer check
        required_keys = {"question_id", "category", "difficulty", "question", "answer"}
        for q in result["questions"]:
            self.assertEqual(set(q.keys()), required_keys)
            self.assertEqual(q["answer"], q["answer"].lower())
            self.assertEqual(q["answer"], q["answer"].strip())

    def test_ambiguity_filter_blocks_tied_sizes_and_duplicate_shapes(self):
        # Two circles of identical size -> should NOT ask "Which object is larger?" or "What color is the circle?"
        metadata = {
            "image_id": "TEST_AMBIGUOUS",
            "image_path": "data/images/TEST_AMBIGUOUS.png",
            "objects": [
                {"id": 1, "type": "circle", "color": "red", "center": [120, 200], "size": 90},
                {"id": 2, "type": "circle", "color": "blue", "center": [280, 200], "size": 90},
            ],
        }
        result = generate_questions_from_metadata(metadata)
        question_texts = [q["question"] for q in result["questions"]]

        self.assertNotIn("Which object is larger?", question_texts)
        self.assertNotIn("Which object is smaller?", question_texts)
        self.assertNotIn("What color is the circle?", question_texts)

    def test_empty_and_single_object_edge_cases(self):
        empty_meta = {"image_id": "EMPTY_01", "image_path": "data/images/EMPTY_01.png", "objects": []}
        empty_res = generate_questions_from_metadata(empty_meta)
        self.assertEqual(empty_res["questions"], [])

        single_meta = {
            "image_id": "SINGLE_01",
            "image_path": "data/images/SINGLE_01.png",
            "objects": [{"id": 1, "type": "triangle", "color": "green", "center": [200, 200], "size": 100}],
        }
        single_res = generate_questions_from_metadata(single_meta)
        self.assertGreaterEqual(len(single_res["questions"]), 3)

    def test_validator_deduplicates_and_normalizes(self):
        raw = [
            {"category": "counting", "difficulty": "easy", "question": "How many shapes?", "answer": " 2 "},
            {"category": "counting", "difficulty": "easy", "question": "how many shapes?", "answer": "2"},
            {"category": "color", "difficulty": "easy", "question": "What color is it?", "answer": "RED"},
            {"category": "invalid_cat", "difficulty": "easy", "question": "Bad category?", "answer": "yes"},
        ]
        cleaned = validate_and_clean_questions("IMG_X", "data/images/IMG_X.png", raw)
        self.assertEqual(len(cleaned["questions"]), 2)
        self.assertEqual(cleaned["questions"][0]["question_id"], "Q1")
        self.assertEqual(cleaned["questions"][1]["answer"], "red")


if __name__ == "__main__":
    unittest.main(verbosity=2)