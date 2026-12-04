"""CLI entrypoint for the Visual Task Factory AI evaluation pipeline."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

from evaluation.evaluator import run_evaluation


def parse_args() -> argparse.Namespace:
    """Parse optional CLI overrides for evaluation paths and request pacing."""
    parser = argparse.ArgumentParser(
        description="Run the Visual Task Factory Gemini VQA evaluation pipeline."
    )
    parser.add_argument(
        "--questions-dir",
        type=Path,
        default=Path("data/questions"),
        help="Directory containing question JSON files (default: data/questions).",
    )
    parser.add_argument(
        "--images-dir",
        type=Path,
        default=Path("data/images"),
        help="Directory for fallback sample images (default: data/images).",
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=Path("data/results"),
        help="Directory where CSV and JSON results are written (default: data/results).",
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=1.0,
        help="Delay in seconds between Gemini API requests (default: 1.0).",
    )
    return parser.parse_args()


def main() -> int:
    """Execute the evaluation pipeline and print summary metrics."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    args = parse_args()

    try:
        rows, summary = run_evaluation(
            questions_dir=args.questions_dir,
            images_dir=args.images_dir,
            results_dir=args.results_dir,
            delay_seconds=args.delay,
        )
    except ValueError as exc:
        logging.error("%s", exc)
        return 1
    except Exception as exc:  # noqa: BLE001
        logging.exception("Evaluation pipeline failed: %s", exc)
        return 1

    print(f"Evaluated {len(rows)} model-question pairs.")
    print(f"Results CSV: {args.results_dir / 'evaluation_results.csv'}")
    print(f"Summary JSON: {args.results_dir / 'summary_metrics.json'}")
    print("Summary Metrics:")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
