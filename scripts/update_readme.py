"""Regenerate the data-driven parts of README.md from the real files.

Numbers in the README are never typed by hand: two blocks between HTML-comment
markers are rewritten from ``data/``.

    python scripts/update_readme.py            # rewrite the blocks
    python scripts/update_readme.py --check    # exit 1 if README is out of date (used by CI/pytest)
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from evaluation.taxonomy import wilson_interval  # noqa: E402

README = ROOT / "README.md"
DATA = ROOT / "data"
CATEGORY_ORDER = ["counting", "color", "shape", "size", "spatial", "existence"]


def _load_json_dir(path: Path) -> list[dict]:
    return [json.loads(p.read_text(encoding="utf-8")) for p in sorted(path.glob("IMG_*.json"))]


def dataset_block() -> str:
    metas = _load_json_dir(DATA / "metadata")
    qfiles = _load_json_dir(DATA / "questions")
    questions = [q for f in qfiles for q in f["questions"]]
    objects = [o for m in metas for o in m["objects"]]
    n_q = len(questions)
    cats = Counter(q["category"] for q in questions)
    diffs = Counter(q["difficulty"] for q in questions)
    yesno = Counter(q["answer"] for q in questions if q["answer"] in ("yes", "no"))
    shapes = Counter(o["type"] for o in objects)
    colors = Counter(o["color"] for o in objects)
    sizes = {tuple(m["canvas_size"]) for m in metas}
    size_txt = ", ".join(f"{w}x{h}" for w, h in sorted(sizes))

    lines = [
        f"- **Scenes:** {len(metas)} deterministic images ({size_txt}); "
        f"**{len(objects)}** objects in total ({len(objects) / len(metas):.2f} per scene).",
        f"- **Questions:** **{n_q:,}** unambiguous QA pairs ({n_q / len(metas):.1f} per scene).",
        "- **Shapes:** " + ", ".join(f"`{k}` {v}" for k, v in sorted(shapes.items())) + ".",
        "- **Colors:** " + ", ".join(f"`{k}` {v}" for k, v in sorted(colors.items())) + ".",
        "- **Yes/no balance:** "
        f"`yes` {yesno['yes']} / `no` {yesno['no']} ({yesno['yes'] / (yesno['yes'] + yesno['no']):.1%} yes).",
        "",
        "| Category | Questions | Share |",
        "| :--- | ---: | ---: |",
    ]
    for c in CATEGORY_ORDER:
        lines.append(f"| `{c}` | {cats.get(c, 0)} | {cats.get(c, 0) / n_q:.1%} |")
    lines += ["", "| Difficulty | Questions | Share |", "| :--- | ---: | ---: |"]
    for d in ("easy", "medium", "hard"):
        lines.append(f"| `{d}` | {diffs.get(d, 0)} | {diffs.get(d, 0) / n_q:.1%} |")
    return "\n".join(lines)


def _pct(correct: int, total: int) -> str:
    if not total:
        return "n/a"
    lo, hi = wilson_interval(correct, total)
    warn = " ⚠" if total < 30 else ""
    return f"{correct / total:.1%} (n={total}, CI {lo:.0%}–{hi:.0%}){warn}"


def results_block() -> str:
    summary_path = DATA / "results" / "summary_metrics.json"
    csv_path = DATA / "results" / "evaluation_results.csv"
    if not summary_path.is_file() or not csv_path.is_file():
        return (
            "_No benchmark results have been generated for the current question set yet._\n\n"
            "Run `python run_eval.py --provider <gemini|groq|openrouter> --models <ids>` and then "
            "`python scripts/update_readme.py` to fill this section automatically."
        )

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    with csv_path.open(newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    models = summary.get("models", [])
    by_model = summary.get("by_model", {})
    totals = {by_model[m]["overall"]["total"] for m in models}
    same_set = len(totals) == 1

    settings = sorted({(r.get("protocol", ""), r.get("image_encoding", ""), r.get("temperature", ""), r.get("prompt_version", "")) for r in rows})
    lines = [
        f"Dataset: **{summary.get('n_scenes')} scenes / {summary.get('n_questions'):,} questions**. "
        "Unanswered, failed and unparsed answers count as **wrong**; `answered-only` is shown for reference. "
        "CI = 95% Wilson interval; ⚠ = n < 30.",
        "",
        "Run settings: " + "; ".join(f"protocol `{p}`, images `{e}`, temperature `{t}`, prompt `{v}`" for p, e, t, v in settings) + ".",
        "",
        "| Model | Accuracy | Coverage (answered ok) | Accuracy, answered only |",
        "| :--- | :--- | :--- | ---: |",
    ]
    for m in models:
        o = by_model[m]["overall"]
        lines.append(
            f"| `{m}` | {_pct(o['correct'], o['total'])} | {o['coverage']:.1%} ({o['answered_ok']}/{o['total']}) | {o['accuracy_answered_only']:.1%} |"
        )
    if not same_set:
        lines += ["", "> ⚠ Models were not evaluated on the same number of questions; do not rank them."]

    lines += ["", "| Category | " + " | ".join(f"`{m}`" for m in models) + " |", "| :--- | " + " | ".join("---:" for _ in models) + " |"]
    for c in CATEGORY_ORDER:
        cells = []
        for m in models:
            b = by_model[m]["by_category"].get(c)
            cells.append(_pct(b["correct"], b["total"]) if b else "n/a")
        lines.append(f"| `{c}` | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def _replace_block(text: str, name: str, body: str) -> str:
    start, end = f"<!-- {name}:START -->", f"<!-- {name}:END -->"
    if start not in text or end not in text:
        raise SystemExit(f"README.md is missing the {start} / {end} markers")
    head, rest = text.split(start, 1)
    _, tail = rest.split(end, 1)
    return f"{head}{start}\n{body}\n{end}{tail}"


def build_readme(current: str) -> str:
    out = _replace_block(current, "DATASET", dataset_block())
    return _replace_block(out, "RESULTS", results_block())


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true", help="exit 1 if README.md is out of date")
    args = parser.parse_args()
    current = README.read_text(encoding="utf-8")
    updated = build_readme(current)
    if args.check:
        if updated != current:
            print("README.md is out of date. Run: python scripts/update_readme.py")
            return 1
        print("README.md is up to date.")
        return 0
    README.write_text(updated, encoding="utf-8", newline="\n")
    print("README.md updated.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
