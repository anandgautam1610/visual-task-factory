"""Harness tests with FAKE backends: fully offline, no API keys."""

import hashlib
import json
import shutil
from pathlib import Path

import pytest

from evaluation.evaluator import CSV_COLUMNS, load_results_csv, run_evaluation, summarize_results
from evaluation.model_api import BatchResult, ModelResult, parse_batch_json_response

ROOT = Path(__file__).resolve().parents[1]


class OracleBackend:
    """Answers correctly using the stored answers; can fail on demand."""

    def __init__(self, answers, fail_first=0, wrong_for=()):
        self.answers, self.calls, self.fail_first, self.wrong_for = answers, [], fail_first, set(wrong_for)

    def ask_batch(self, model, image_png, questions, **_):
        self.calls.append((model, [q["question_id"] for q in questions]))
        assert image_png[:8] == b"\x89PNG\r\n\x1a\n"  # always PNG
        if self.fail_first > 0:
            self.fail_first -= 1
            return BatchResult(status="error", error_message="HTTP 429")
        h = hashlib.sha1(image_png).hexdigest()
        preds = {q["question_id"]: ("WRONG" if q["question_id"] in self.wrong_for else self.answers[(h, q["question"])]) for q in questions}
        return BatchResult(raw_response=json.dumps(preds), predictions=preds, status="ok")

    def ask(self, model, image_png, question, **_):
        self.calls.append((model, question))
        if self.fail_first > 0:
            self.fail_first -= 1
            return ModelResult(status="error", error_message="boom")
        ans = self.answers[(hashlib.sha1(image_png).hexdigest(), question)]
        return ModelResult(raw_response=ans, parsed_prediction=ans)


@pytest.fixture()
def env(tmp_path):
    qdir, idir = tmp_path / "q", tmp_path / "i"
    qdir.mkdir(), idir.mkdir()
    answers = {}
    for n in (1, 2):
        shutil.copy(ROOT / "data/images" / f"IMG_00{n}.png", idir)
        from PIL import Image
        from evaluation.model_api import encode_png
        with Image.open(idir / f"IMG_00{n}.png") as im:
            h = hashlib.sha1(encode_png(im)).hexdigest()
        payload = json.loads((ROOT / "data/questions" / f"IMG_00{n}.json").read_text())
        for q in payload["questions"]:
            answers[(h, q["question"])] = q["answer"]
        (qdir / f"IMG_00{n}.json").write_text(json.dumps(payload))
    return dict(questions_dir=qdir, images_dir=idir, results_dir=tmp_path / "r"), answers


def test_all_models_get_identical_questions_and_resume_is_idempotent(env):
    kw, answers = env
    backend = OracleBackend(answers)
    rows, summary = run_evaluation(**kw, models=["a", "b"], client=backend)
    keys = {m: {(r["image_id"], r["question_id"]) for r in rows if r["model"] == m} for m in ("a", "b")}
    assert keys["a"] == keys["b"] and len(keys["a"]) == summary["n_questions"]
    assert summary["by_model"]["a"]["overall"]["accuracy"] == 1.0
    n_calls = len(backend.calls)
    rows2, _ = run_evaluation(**kw, models=["a", "b"], client=backend)
    assert len(backend.calls) == n_calls and len(rows2) == len(rows)  # nothing re-run, no duplicates


def test_failures_are_kept_counted_wrong_and_retried_in_place(env):
    kw, answers = env
    backend = OracleBackend(answers, fail_first=1)
    rows, summary = run_evaluation(**kw, models=["a"], client=backend)
    bad = [r for r in rows if r["status"] != "ok"]
    assert bad and all(r["error_message"] for r in bad)  # kept, with a reason
    o = summary["by_model"]["a"]["overall"]
    assert o["coverage"] < 1 and o["accuracy"] < 1  # counted against the model

    rows2, summary2 = run_evaluation(**kw, models=["a"], client=backend)  # no retry flag
    assert sum(r["status"] != "ok" for r in rows2) == len(bad)  # unchanged
    rows3, summary3 = run_evaluation(**kw, models=["a"], client=backend, retry_errors=True)
    assert all(r["status"] == "ok" for r in rows3)
    assert len(rows3) == len(rows)  # upsert, no duplicates
    assert summary3["by_model"]["a"]["overall"]["accuracy"] == 1.0


def test_csv_schema_and_raw_response_stored(env):
    kw, answers = env
    run_evaluation(**kw, models=["a"], client=OracleBackend(answers), max_images=1)
    rows = load_results_csv(kw["results_dir"] / "evaluation_results.csv")
    assert set(CSV_COLUMNS) <= set(rows[0])
    assert rows[0]["raw_response"] and rows[0]["parsed_prediction"]
    assert rows[0]["image_encoding"] == "png" and rows[0]["prompt_version"].startswith("v2-")
    summary = json.loads((kw["results_dir"] / "summary_metrics.json").read_text())
    assert summary["n_scenes"] == 2  # denominator is the FULL dataset even with --limit
    first = len(json.loads((kw["questions_dir"] / "IMG_001.json").read_text())["questions"])
    assert summary["by_model"]["a"]["overall"]["total"] == summary["n_questions"]
    assert summary["by_model"]["a"]["overall"]["answered_ok"] == first


def test_mixing_protocols_is_refused(env):
    kw, answers = env
    run_evaluation(**kw, models=["a"], client=OracleBackend(answers), batched=True)
    with pytest.raises(ValueError, match="protocol"):
        run_evaluation(**kw, models=["b"], client=OracleBackend(answers), batched=False)


def test_single_protocol_and_summarize_only(env):
    kw, answers = env
    run_evaluation(**kw, models=["a"], client=OracleBackend(answers), batched=False, max_workers=3)
    (kw["results_dir"] / "summary_metrics.json").unlink()
    summary = summarize_results(kw["results_dir"], kw["questions_dir"], kw["images_dir"])
    assert summary["by_model"]["a"]["overall"]["accuracy"] == 1.0


def test_legacy_csv_is_readable(tmp_path):
    p = tmp_path / "old.csv"
    p.write_text("model,image_id,question_id,category,difficulty,expected,predicted,correct\nm,I1,Q1,color,easy,red,ERROR: x,False\n")
    row = load_results_csv(p)[0]
    assert row["status"] == "error" and row["parsed_prediction"].startswith("ERROR")


def test_batch_json_parser():
    assert parse_batch_json_response('```json\n{"Q1": "3", "Q2": "red"}\n```') == {"Q1": "3", "Q2": "red"}
    assert parse_batch_json_response('<think>x</think> sure {"Q1": 4}') == {"Q1": "4"}
    assert parse_batch_json_response("no json") == {}
