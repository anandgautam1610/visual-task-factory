"""Visual Task Factory evaluation pipeline package."""

from evaluation.evaluator import ensure_sample_data, load_question_records, run_evaluation
from evaluation.metrics import compute_summary_metrics, is_correct, normalize_answer
from evaluation.model_api import (
    DEFAULT_MODELS,
    PRIMARY_MODEL,
    SYSTEM_PROMPT,
    ask_model,
    create_client,
    discover_working_models,
    query_model,
)

__all__ = [
    "DEFAULT_MODELS",
    "PRIMARY_MODEL",
    "SYSTEM_PROMPT",
    "ask_model",
    "compute_summary_metrics",
    "create_client",
    "discover_working_models",
    "ensure_sample_data",
    "is_correct",
    "load_question_records",
    "normalize_answer",
    "query_model",
    "run_evaluation",
]
