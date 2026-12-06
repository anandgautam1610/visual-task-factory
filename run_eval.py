"""CLI entrypoint for the Visual Task Factory evaluation pipeline.

Typical workflow (same questions, protocol and image encoding for every model):

    python run_eval.py --provider gemini --models gemini-3.1-flash-lite --limit 2   # smoke test
    python run_eval.py --provider gemini --models gemini-3.1-flash-lite,gemini-3.5-flash-lite
    python run_eval.py --provider groq   --models qwen/qwen3.8-27b
    python run_eval.py --retry-errors ...        # re-run rows whose status is not "ok"
    python run_eval.py --summarize-only          # rebuild summary_metrics.json from the CSV
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from evaluation.evaluator import run_evaluation, summarize_results


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the Visual Task Factory VQA evaluation pipeline.")
    parser.add_argument("--questions-dir", type=Path, default=ROOT_DIR / "data" / "questions", help="Question JSON directory.")
    parser.add_argument("--images-dir", type=Path, default=ROOT_DIR / "data" / "images", help="Scene image directory.")
    parser.add_argument("--results-dir", type=Path, default=ROOT_DIR / "data" / "results", help="Where the CSV and summary JSON are written.")
    parser.add_argument("--provider", choices=("auto", "groq", "openrouter", "gemini"), default="auto",
                        help="Backend to use (auto: Groq if GROQ_API_KEY is set, else OpenRouter, else Gemini).")
    parser.add_argument("--models", type=str, default="",
                        help="Comma-separated model IDs to evaluate on EVERY scene (default: auto-discover).")
    parser.add_argument("--protocol", choices=("batched", "single"), default="batched",
                        help="batched: one call per image returning JSON; single: one call per question. "
                             "Use the same protocol for all models you compare.")
    parser.add_argument("--no-batched", action="store_true", help="Deprecated alias for --protocol single.")
    parser.add_argument("--limit", "--max-images", dest="limit", type=int, default=0,
                        help="Only process the first N scenes (smoke test). 0 = all scenes.")
    parser.add_argument("--retry-errors", action="store_true",
                        help="Also re-run rows whose status is not 'ok' (error / empty / unparsed).")
    parser.add_argument("--delay", type=float, default=1.5, help="Seconds to wait between API requests.")
    parser.add_argument("--max-workers", type=int, default=1, help="Threads for --protocol single (default 1).")
    parser.add_argument("--summarize-only", action="store_true",
                        help="Do not call any API: rebuild summary_metrics.json from evaluation_results.csv.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    args = parse_args(argv)

    try:
        if args.summarize_only:
            summary = summarize_results(args.results_dir, args.questions_dir, args.images_dir)
            print(f"Summary JSON: {args.results_dir / 'summary_metrics.json'}")
            print(json.dumps(summary, indent=2))
            return 0

        models = [m.strip() for m in args.models.split(",") if m.strip()] or None
        rows, summary = run_evaluation(
            questions_dir=args.questions_dir,
            images_dir=args.images_dir,
            results_dir=args.results_dir,
            models=models,
            provider=args.provider,
            delay_seconds=args.delay,
            max_workers=args.max_workers,
            max_images=args.limit or None,
            batched=not (args.no_batched or args.protocol == "single"),
            retry_errors=args.retry_errors,
        )
    except ValueError as exc:
        logging.error("%s", exc)
        return 1
    except Exception as exc:  # noqa: BLE001
        logging.exception("Evaluation pipeline failed: %s", exc)
        return 1

    print(f"Rows in results file: {len(rows)}")
    print(f"Results CSV: {args.results_dir / 'evaluation_results.csv'}")
    print(f"Summary JSON: {args.results_dir / 'summary_metrics.json'}")
    for model, stats in summary.get("by_model", {}).items():
        o = stats["overall"]
        print(f"  {model}: accuracy {o['accuracy']:.1%} | coverage {o['coverage']:.1%} ({o['answered_ok']}/{o['total']} answered ok)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
