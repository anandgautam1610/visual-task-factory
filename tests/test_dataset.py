"""Offline dataset checks, including proof that the validators actually catch damage."""

import json
import shutil
from pathlib import Path

import pytest

from question_generator.validation import validate_dataset as validate_questions
from tests.validate_dataset import ROOT, validate_dataset


def test_shipped_scenes_are_valid():
    errors = validate_dataset()
    assert not errors, "\n".join(errors[:20])


def test_shipped_questions_recompute_from_metadata():
    errors = validate_questions(ROOT / "data" / "questions", ROOT / "data" / "metadata")
    assert not errors, "\n".join(errors[:20])


@pytest.fixture()
def data_copy(tmp_path):
    for sub in ("images", "metadata", "questions"):
        shutil.copytree(ROOT / "data" / sub, tmp_path / "data" / sub)
    return tmp_path


def test_validator_catches_wrong_metadata_color(data_copy):
    p = data_copy / "data" / "metadata" / "IMG_001.json"
    meta = json.loads(p.read_text())
    meta["objects"][0]["color"] = "purple" if meta["objects"][0]["color"] != "purple" else "red"
    p.write_text(json.dumps(meta))
    assert validate_dataset(data_copy)


def test_validator_catches_missing_image(data_copy):
    (data_copy / "data" / "images" / "IMG_002.png").unlink()
    assert validate_dataset(data_copy)


def test_validator_catches_hidden_object_in_image(data_copy):
    from PIL import Image, ImageDraw

    p = data_copy / "data" / "images" / "IMG_003.png"
    img = Image.open(p).convert("RGB")
    ImageDraw.Draw(img).rectangle((0, 0, 4, 4), fill="red")  # extra red blob not in metadata
    img.save(p)
    assert validate_dataset(data_copy)


def test_question_validator_catches_wrong_answer(data_copy):
    p = data_copy / "data" / "questions" / "IMG_004.json"
    payload = json.loads(p.read_text())
    q = payload["questions"][0]  # count_total
    q["answer"] = str(int(q["answer"]) + 1)
    p.write_text(json.dumps(payload))
    errors = validate_questions(data_copy / "data" / "questions", data_copy / "data" / "metadata")
    assert any("IMG_004" in e and "recomputed" in e for e in errors)


def test_question_validator_catches_duplicate_text(data_copy):
    p = data_copy / "data" / "questions" / "IMG_005.json"
    payload = json.loads(p.read_text())
    payload["questions"].append({**payload["questions"][0], "question_id": "Q99"})
    p.write_text(json.dumps(payload))
    errors = validate_questions(data_copy / "data" / "questions", data_copy / "data" / "metadata")
    assert any("duplicate question text" in e for e in errors)
