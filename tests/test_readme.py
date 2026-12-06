"""The numbers in README.md are generated; the file must match the data."""

from scripts.update_readme import README, build_readme


def test_readme_is_up_to_date():
    current = README.read_text(encoding="utf-8")
    assert build_readme(current) == current, "README is stale: run `python scripts/update_readme.py`"
