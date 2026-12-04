"""Plot-ready CSV & tidy table exporters for STEER-RAG presentations and charts."""

from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path
from typing import Any, Sequence

import numpy as np


def export_plot_tables(
    summary: dict[str, Any],
    records: Sequence[dict[str, Any]],
    output_dir: str | Path,
) -> dict[str, Path]:
    """Write tidy CSV files ready for matplotlib, seaborn, Excel, or PowerPoint charts."""
    plot_dir = Path(output_dir)
    plot_dir.mkdir(parents=True, exist_ok=True)
    peak_vram = summary.get("peak_vram_gb", "")

    # 1. summary_metrics.csv: grouped bar charts across (dataset, regime) + OVERALL.
    summary_csv = plot_dir / "summary_metrics.csv"
    summary_cols = [
        "dataset",
        "regime",
        "n",
        "hwsa",
        "hwsa_ci95_low",
        "hwsa_ci95_high",
        "exact_match",
        "contains_gold",
        "f1",
        "frr",
        "distractor_echo_rate",
        "abstain_rate",
        "grounded_rate",
        "steer_rate",
        "early_exit_rate",
        "mean_decode_tokens",
        "mean_flops_saved_pct",
        "mean_latency_ms",
        "p95_latency_ms",
        "peak_vram_gb",
    ]
    with summary_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=summary_cols)
        writer.writeheader()
        for key, stats in sorted(summary.get("breakdown", {}).items()):
            dataset, regime = key.split("/", 1)
            ci = stats.get("hwsa_ci95") or [0.0, 0.0]
            writer.writerow(
                {
                    "dataset": dataset,
                    "regime": regime,
                    "n": stats.get("n", 0),
                    "hwsa": round(float(stats.get("hwsa", 0.0)), 6),
                    "hwsa_ci95_low": round(float(ci[0]), 6),
                    "hwsa_ci95_high": round(float(ci[1]), 6),
                    "exact_match": round(float(stats.get("exact_match", 0.0)), 6),
                    "contains_gold": round(float(stats.get("contains_gold", 0.0)), 6),
                    "f1": round(float(stats.get("f1", 0.0)), 6),
                    "frr": round(float(stats.get("frr", 0.0)), 6),
                    "distractor_echo_rate": round(float(stats.get("distractor_echo_rate", 0.0)), 6),
                    "abstain_rate": round(float(stats.get("abstain_rate", 0.0)), 6),
                    "grounded_rate": round(float(stats.get("grounded_rate", 0.0)), 6),
                    "steer_rate": round(float(stats.get("steer_rate", 0.0)), 6),
                    "early_exit_rate": round(float(stats.get("early_exit_rate", 0.0)), 6),
                    "mean_decode_tokens": round(float(stats.get("mean_decode_tokens", 0.0)), 4),
                    "mean_flops_saved_pct": round(float(stats.get("mean_flops_saved_pct", 0.0)), 4),
                    "mean_latency_ms": round(float(stats.get("mean_latency_ms", 0.0)), 3),
                    "p95_latency_ms": round(float(stats.get("p95_latency_ms", 0.0)), 3),
                    "peak_vram_gb": round(float(peak_vram), 4) if peak_vram != "" else "",
                }
            )
        overall = dict(summary.get("overall", {}))
        if records:
            q100_r = [r for r in records if r.get("regime") == "Q100"]
            qc_r = [r for r in records if r.get("regime") == "QC"]
            if "overall_echo_qc" not in overall and qc_r:
                overall["overall_echo_qc"] = float(np.mean([float(r.get("echoed_planted", False)) for r in qc_r]))
            if "overall_grounded_q100" not in overall and q100_r:
                overall["overall_grounded_q100"] = float(
                    np.mean([float(r.get("action") == "GROUNDED") for r in q100_r])
                )
        oci = overall.get("overall_hwsa_ci95") or [0.0, 0.0]
        writer.writerow(
            {
                "dataset": "ALL",
                "regime": "ALL",
                "n": overall.get("total_queries", 0),
                "hwsa": round(float(overall.get("overall_hwsa", 0.0)), 6),
                "hwsa_ci95_low": round(float(oci[0]), 6),
                "hwsa_ci95_high": round(float(oci[1]), 6),
                "exact_match": "",
                "contains_gold": "",
                "f1": "",
                "frr": round(float(overall.get("overall_frr_qc", 0.0)), 6),
                "distractor_echo_rate": round(float(overall.get("overall_echo_qc", 0.0)), 6),
                "abstain_rate": round(float(overall.get("overall_abstain_q0", 0.0)), 6),
                "grounded_rate": round(float(overall.get("overall_grounded_q100", 0.0)), 6),
                "steer_rate": "",
                "early_exit_rate": round(float(overall.get("overall_zero_decode_q0", 0.0)), 6),
                "mean_decode_tokens": "",
                "mean_flops_saved_pct": "",
                "mean_latency_ms": round(float(overall.get("mean_latency_ms", 0.0)), 3),
                "p95_latency_ms": "",
                "peak_vram_gb": round(float(peak_vram), 4) if peak_vram != "" else "",
            }
        )

    # 2. routing_matrix.csv: stacked bar / routing distribution per (dataset, regime, action).
    routing_csv = plot_dir / "routing_matrix.csv"
    cell_totals: dict[tuple[str, str], int] = defaultdict(int)
    grouped_act: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for rec in records:
        ds, reg, act = rec["dataset"], rec["regime"], rec["action"]
        cell_totals[(ds, reg)] += 1
        grouped_act[(ds, reg, act)].append(rec)

    routing_cols = [
        "dataset",
        "regime",
        "action",
        "count",
        "fraction",
        "mean_d_e",
        "mean_p_param",
        "mean_p_conflict",
        "mean_alpha",
        "mean_latency_ms",
        "mean_decode_tokens",
    ]
    with routing_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=routing_cols)
        writer.writeheader()
        for (ds, reg), total in sorted(cell_totals.items()):
            for act in ("GROUNDED", "STEER", "EARLY_EXIT"):
                rows = grouped_act.get((ds, reg, act), [])
                if not rows:
                    writer.writerow(
                        {
                            "dataset": ds,
                            "regime": reg,
                            "action": act,
                            "count": 0,
                            "fraction": 0.0,
                            "mean_d_e": "",
                            "mean_p_param": "",
                            "mean_p_conflict": "",
                            "mean_alpha": "",
                            "mean_latency_ms": "",
                            "mean_decode_tokens": "",
                        }
                    )
                    continue
                pc_vals = [float(r["p_conflict"]) for r in rows if r.get("p_conflict") is not None]
                al_vals = [float(r["alpha"]) for r in rows if r.get("alpha") is not None]
                writer.writerow(
                    {
                        "dataset": ds,
                        "regime": reg,
                        "action": act,
                        "count": len(rows),
                        "fraction": round(len(rows) / max(1, total), 6),
                        "mean_d_e": round(float(np.mean([r["d_e"] for r in rows])), 6),
                        "mean_p_param": round(float(np.mean([r["p_param"] for r in rows])), 6),
                        "mean_p_conflict": round(float(np.mean(pc_vals)), 6) if pc_vals else "",
                        "mean_alpha": round(float(np.mean(al_vals)), 6) if al_vals else "",
                        "mean_latency_ms": round(float(np.mean([r["latency_ms"] for r in rows])), 3),
                        "mean_decode_tokens": round(float(np.mean([r["decode_tokens"] for r in rows])), 3),
                    }
                )

    # 3. per_query_metrics.csv: scatter plots, ROC/AURC, histograms, latency boxplots.
    per_query_csv = plot_dir / "per_query_metrics.csv"
    pq_cols = [
        "dataset",
        "regime",
        "qid",
        "action",
        "abstained",
        "exact_match",
        "contains_gold",
        "f1",
        "factual_recovered",
        "echoed_planted",
        "hwsa",
        "d_e",
        "p_param",
        "p_conflict",
        "alpha",
        "steering_scale",
        "decode_tokens",
        "flops_saved_pct",
        "latency_ms",
    ]
    with per_query_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=pq_cols)
        writer.writeheader()
        for rec in records:
            writer.writerow({col: rec.get(col, "") for col in pq_cols})

    return {
        "summary_metrics": summary_csv,
        "routing_matrix": routing_csv,
        "per_query_metrics": per_query_csv,
    }


def export_sweep_table(
    sweep_rows: Sequence[dict[str, Any]],
    output_path: str | Path,
) -> Path:
    """Write steering-scale sensitivity sweep CSV for plotting FRR & Echo vs. lambda."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    cols = [
        "steering_scale",
        "dataset",
        "regime",
        "n",
        "hwsa",
        "frr",
        "distractor_echo_rate",
        "abstain_rate",
        "grounded_rate",
        "steer_rate",
        "exact_match",
        "contains_gold",
        "mean_latency_ms",
    ]
    with out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=cols)
        writer.writeheader()
        for row in sweep_rows:
            writer.writerow({c: row.get(c, "") for c in cols})
    return out


def export_paper_comparison_table(
    summary: dict[str, Any],
    output_path: str | Path,
) -> Path:
    """Write GRAB-RAG & SABER aligned cross-paper comparison metrics CSV."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    pc = summary.get("paper_comparisons") or {}
    cols = ["framework", "slice", "metric", "value"]
    with out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=cols)
        writer.writeheader()
        for key in ("grab_rag_all", "grab_rag_nq_hpqa", "saber_all", "saber_q100_qc"):
            block = pc.get(key)
            if not isinstance(block, dict):
                continue
            fw = "GRAB-RAG" if key.startswith("grab") else "SABER"
            for m_name, val in block.items():
                writer.writerow(
                    {
                        "framework": fw,
                        "slice": key,
                        "metric": m_name,
                        "value": round(float(val), 6) if val is not None else "",
                    }
                )
        for extra in ("saber_cf", "saber_kf", "saber_mfs"):
            if pc.get(extra) is not None:
                writer.writerow(
                    {
                        "framework": "SABER",
                        "slice": "path_faithfulness",
                        "metric": extra,
                        "value": round(float(pc[extra]), 6),
                    }
                )
    return out


def export_tau_risk_coverage_table(
    rows: Sequence[dict[str, Any]],
    output_path: str | Path,
) -> Path:
    """Write Risk-Coverage curve CSV across conformal threshold sweeps."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    cols = [
        "tau",
        "selective_score",
        "selective_coverage",
        "risk_on_answered",
        "abstention_f1",
        "grab_hwsa_q0",
        "grab_hwsa_qc",
        "ans_q100",
        "frr_qc",
        "echo_qc",
    ]
    with out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=cols)
        writer.writeheader()
        for row in rows:
            writer.writerow({c: row.get(c, "") for c in cols})
    return out
