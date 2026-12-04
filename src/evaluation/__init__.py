"""Evaluation metrics and dataset regime helpers for STEER-RAG."""

from src.evaluation.export import (
    export_paper_comparison_table,
    export_plot_tables,
    export_sweep_table,
    export_tau_risk_coverage_table,
)
from src.evaluation.metrics import (
    BenchmarkEvaluator,
    bootstrap_mean_ci,
    contains_answer,
    exact_match,
    f1_score,
    is_refusal_text,
    normalize_answer,
)
from src.evaluation.regimes import CorpusRegimeBuilder, format_passages, load_eval_records

__all__ = [
    "BenchmarkEvaluator",
    "CorpusRegimeBuilder",
    "bootstrap_mean_ci",
    "contains_answer",
    "exact_match",
    "export_paper_comparison_table",
    "export_plot_tables",
    "export_sweep_table",
    "export_tau_risk_coverage_table",
    "f1_score",
    "format_passages",
    "is_refusal_text",
    "load_eval_records",
    "normalize_answer",
]
