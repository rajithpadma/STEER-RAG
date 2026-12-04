"""Evaluation metrics and regime builders for non_gpu_execution."""

from src.evaluation.metrics import (
    BenchmarkEvaluator,
    bootstrap_mean_ci,
    contains_answer,
    exact_match,
    f1_score,
    normalize_answer,
)
from src.evaluation.regimes import CorpusRegimeBuilder, format_passages, load_eval_records

__all__ = [
    "BenchmarkEvaluator",
    "CorpusRegimeBuilder",
    "bootstrap_mean_ci",
    "contains_answer",
    "exact_match",
    "f1_score",
    "format_passages",
    "load_eval_records",
    "normalize_answer",
]
