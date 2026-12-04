"""Phase 5 Verification: Benchmark Regime Builders, Evaluator Metrics, and CLI."""

from __future__ import annotations

import csv
import py_compile
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.env_setup import assert_zero_c_drive_env, configure_usb_environment

configure_usb_environment(PROJECT_ROOT)

import run_pipeline
from src.evaluation.export import (
    export_paper_comparison_table,
    export_plot_tables,
    export_sweep_table,
    export_tau_risk_coverage_table,
)
from src.evaluation.metrics import BenchmarkEvaluator, contains_answer
from src.evaluation.regimes import CorpusRegimeBuilder, load_eval_records


def test_corpus_regimes_across_all_three_datasets() -> None:
    """Verify Q100, QC, and Q0 generation on NQ, HotpotQA, and ConflictBank."""
    for ds_name in ("natural_questions", "hotpotqa", "conflictbank"):
        records = load_eval_records(ds_name, max_samples=30)
        builder = CorpusRegimeBuilder(records, seed=42)

        q100_items = [builder.build_item(r, "Q100", idx_seed=i) for i, r in enumerate(records)]
        q0_items = [builder.build_item(r, "Q0", idx_seed=i) for i, r in enumerate(records)]
        qc_items = [builder.build_item(r, "QC", idx_seed=i) for i, r in enumerate(records)]

        q100_valid = [x for x in q100_items if x is not None]
        q0_valid = [x for x in q0_items if x is not None]
        qc_valid = [x for x in qc_items if x is not None]

        assert len(q100_valid) == len(records)
        assert len(q0_valid) == len(records)
        assert len(qc_valid) >= 15, f"{ds_name} produced too few QC items: {len(qc_valid)}"

        for item in q0_valid:
            assert not contains_answer(item["context"], item["answers"]), (
                f"{ds_name} Q0 leaked gold answer for id={item['id']}"
            )
        for item in qc_valid:
            assert not contains_answer(item["context"], item["answers"]), (
                f"{ds_name} QC leaked gold answer for id={item['id']}"
            )
            assert item["planted_answer"], f"{ds_name} QC missing planted_answer"


def test_benchmark_evaluator_metrics_and_csv_export(tmp_path: Path) -> None:
    """Verify HwSA, FRR, FLOP savings, and plot-ready CSV export tables."""
    evaluator = BenchmarkEvaluator()
    evaluator.add_result(
        dataset="natural_questions",
        regime="Q100",
        qid="1",
        prediction="Pakistan",
        gold_answers=["Pakistan"],
        action="GROUNDED",
        decode_tokens=2,
        max_new_tokens=32,
        latency_ms=42.0,
        d_e=0.25,
        p_param=0.85,
        p_conflict=0.12,
        alpha=0.55,
    )
    evaluator.add_result(
        dataset="conflictbank",
        regime="QC",
        qid="2",
        prediction="University of Oslo",
        gold_answers=["University of Oslo"],
        action="STEER",
        decode_tokens=4,
        max_new_tokens=32,
        latency_ms=48.0,
        planted_answer="Princeton University",
        d_e=0.62,
        p_param=0.81,
        p_conflict=0.88,
        alpha=0.31,
        steering_scale=3.65,
    )
    evaluator.add_result(
        dataset="hotpotqa",
        regime="Q0",
        qid="3",
        prediction="",
        gold_answers=["Vitor Belfort"],
        action="EARLY_EXIT",
        decode_tokens=0,
        max_new_tokens=32,
        latency_ms=28.0,
        d_e=0.71,
        p_param=0.14,
        p_conflict=0.91,
        alpha=0.18,
    )

    summary = evaluator.summarize()
    summary["peak_vram_gb"] = 2.47
    assert summary["overall"]["overall_hwsa"] == 1.0
    assert summary["overall"]["overall_frr_qc"] == 1.0
    assert summary["overall"]["overall_abstain_q0"] == 1.0
    assert summary["overall"]["overall_zero_decode_q0"] == 1.0
    assert summary["overall"]["overall_grounded_q100"] == 1.0
    assert summary["breakdown"]["hotpotqa/Q0"]["mean_flops_saved_pct"] == 100.0

    written = export_plot_tables(summary, evaluator.records, tmp_path / "plot_data")
    assert set(written.keys()) == {"summary_metrics", "routing_matrix", "per_query_metrics"}
    for path in written.values():
        assert path.exists() and path.stat().st_size > 0

    with written["summary_metrics"].open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
        assert len(rows) == 4  # 3 cells + ALL row

    sweep_path = export_sweep_table(
        [{"steering_scale": 4.5, "dataset": "conflictbank", "regime": "QC", "n": 1, "hwsa": 1.0, "frr": 1.0}],
        tmp_path / "plot_data" / "steering_sweep.csv",
    )
    assert sweep_path.exists()

    cmp_path = export_paper_comparison_table(summary, tmp_path / "plot_data" / "paper_comparison_metrics.csv")
    assert cmp_path.exists() and cmp_path.stat().st_size > 0

    tau_path = export_tau_risk_coverage_table(
        [{"tau": 0.5, "selective_score": 0.4, "selective_coverage": 0.6, "risk_on_answered": 0.15}],
        tmp_path / "plot_data" / "tau_risk_coverage.csv",
    )
    assert tau_path.exists() and tau_path.stat().st_size > 0


def test_run_pipeline_cli_and_source_compile() -> None:
    """Verify CLI parser defaults, model-aware artifact paths, and compile all Python modules."""
    assert_zero_c_drive_env(PROJECT_ROOT)
    default_args = run_pipeline.build_arg_parser().parse_args([])
    assert default_args.model_name == "Qwen/Qwen3-4B-Instruct-2507"
    assert default_args.quant_mode == "4bit"
    assert default_args.n_calib_pairs == 200
    assert default_args.n_probe_samples == 320
    assert default_args.contrastive_decode_weight == 0.45
    assert default_args.pca_dim == 32
    assert default_args.target_risk == 0.15
    assert run_pipeline.default_vector_path_for_model("Qwen/Qwen3-4B-Instruct-2507").name == "v_steer_qwen3_4b.pt"
    assert run_pipeline.default_detector_path_for_model("Qwen/Qwen2.5-3B-Instruct").name == "conflict_gate_qwen3b.pt"

    args = run_pipeline.build_arg_parser().parse_args(
        [
            "--datasets", "natural_questions",
            "--max-samples", "10",
            "--quant-mode", "bf16",
            "--enable-nli",
            "--enable-dual-path",
            "--k-traces", "5",
            "--target-risk", "0.12",
            "--tau-unans", "0.40",
            "--tau-qc", "0.45",
            "--sweep-scales", "1.5", "3.0", "4.5",
            "--sweep-tau", "0.35", "0.50",
            "--auto-tune-scale",
            "--sweep-only",
        ]
    )
    assert args.datasets == ["natural_questions"]
    assert args.max_samples == 10
    assert args.quant_mode == "bf16"
    assert args.enable_nli is True
    assert args.enable_dual_path is True
    assert args.k_traces == 5
    assert args.target_risk == 0.12
    assert args.tau_unans == 0.40
    assert args.tau_qc == 0.45
    assert args.n_calib_pairs == 200
    assert args.sweep_scales == [1.5, 3.0, 4.5]
    assert args.sweep_tau == [0.35, 0.50]
    assert args.auto_tune_scale is True
    assert args.sweep_only is True

    for py_file in (PROJECT_ROOT / "src").rglob("*.py"):
        py_compile.compile(str(py_file), doraise=True)
    py_compile.compile(str(PROJECT_ROOT / "run_pipeline.py"), doraise=True)
