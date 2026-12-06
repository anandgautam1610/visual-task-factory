import pytest

from evaluation.taxonomy import (
    API_ERROR, ATTR_HALLUCINATION, ATTR_MIXUP, ATTR_UNKNOWN_SCENE, FALSE_NEGATIVE, FALSE_POSITIVE,
    FAILURE_BUCKETS, FORMAT_ERROR, LARGE_COUNT, OFF_BY_ONE, SIZE_ERROR, SPATIAL_FLIP, WRONG_OBJECT,
    classify_failure, format_pct, scene_attributes, wilson_interval,
)

SCENE = scene_attributes({"objects": [{"color": "red", "type": "circle"}, {"color": "blue", "type": "square"}]})


def row(expected, pred, category="color", status="ok", question="", **kw):
    return {"expected": expected, "parsed_prediction": pred, "category": category, "status": status, "question": question, **kw}


@pytest.mark.parametrize(
    "r,scene,bucket",
    [
        (row("3", "", status="error"), SCENE, API_ERROR),                      # status beats everything
        (row("3", "4", status="empty"), SCENE, API_ERROR),
        (row("3", "4", status="unparsed"), SCENE, FORMAT_ERROR),
        (row("3", "4", "counting"), SCENE, OFF_BY_ONE),
        (row("3", "two", "counting"), SCENE, OFF_BY_ONE),
        (row("3", "9", "counting"), SCENE, LARGE_COUNT),
        (row("3", "many shapes", "counting"), SCENE, FORMAT_ERROR),
        (row("3", "3 or 4", "counting"), SCENE, FORMAT_ERROR),
        (row("no", "yes", "existence"), SCENE, FALSE_POSITIVE),
        (row("yes", "no", "existence"), SCENE, FALSE_NEGATIVE),
        (row("yes", "no", "spatial"), SCENE, SPATIAL_FLIP),
        (row("yes", "maybe", "existence"), SCENE, FORMAT_ERROR),
        (row("red", "blue", "color"), SCENE, ATTR_MIXUP),                      # blue exists in scene
        (row("red", "green", "color"), SCENE, ATTR_HALLUCINATION),             # green does not
        (row("red", "pink", "color"), SCENE, ATTR_HALLUCINATION),
        (row("red", "red or blue", "color"), SCENE, FORMAT_ERROR),
        (row("circle", "square", "shape"), SCENE, ATTR_MIXUP),
        (row("circle", "triangle", "shape"), SCENE, ATTR_HALLUCINATION),
        (row("red", "blue", "size", question="Which is larger, the red circle or the blue square? Answer with the color."), SCENE, SIZE_ERROR),
        (row("circle", "square", "spatial"), SCENE, WRONG_OBJECT),
        (row("circle", "triangle", "spatial"), SCENE, ATTR_HALLUCINATION),
        (row("red", "blue", "color"), None, ATTR_UNKNOWN_SCENE),
        ({"expected": "3", "predicted": "ERROR: boom", "category": "counting"}, SCENE, API_ERROR),   # legacy row
        ({"expected": "3", "predicted": "4", "category": "counting"}, SCENE, OFF_BY_ONE),            # legacy row
    ],
)
def test_buckets(r, scene, bucket):
    result = classify_failure(r, scene)
    assert result == bucket
    assert result in FAILURE_BUCKETS


def test_wilson():
    lo, hi = wilson_interval(50, 100)
    assert 0.40 < lo < 0.41 and 0.59 < hi < 0.60
    assert wilson_interval(0, 0) == (0.0, 0.0)
    assert wilson_interval(10, 10)[1] == 1.0
    assert "low n" in format_pct(3, 5) and "low n" not in format_pct(30, 60)
