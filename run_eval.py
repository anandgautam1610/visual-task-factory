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
        "--provider",
        choices=("auto", "groq", "openrouter", "gemini"),
        default="auto",
        help="Model provider for unevaluated scenes (default: auto, prioritizing Groq if GROQ_API_KEY is set).",
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=1.5,
        help="Delay in seconds between API requests (default: 1.5).",
    )
    parser.add_argument(
        "--max-workers",
        type=int,
        default=1,
        help="Number of concurrent evaluation worker threads (default: 1, sequential).",
    )
    parser.add_argument(
        "--max-images",
        type=int,
        default=0,
        help="Number of images to evaluate (default: 0 for all 51 scenes).",
    )
    parser.add_argument(
        "--no-batched",
        action="store_true",
        help="Disable batched 1-call-per-image JSON mode and query 1 question per request.",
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
        max_images = None if args.max_images == 0 else args.max_images
        rows, summary = run_evaluation(
            questions_dir=args.questions_dir,
            images_dir=args.images_dir,
            results_dir=args.results_dir,
            provider=args.provider,
            delay_seconds=args.delay,
            max_workers=args.max_workers,
            max_images=max_images,
            batched=not args.no_batched,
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
