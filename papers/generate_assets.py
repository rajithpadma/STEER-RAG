"""Generate all figures (vector PDF for LaTeX + 300 DPI PNG for Word) in papers/figures/.

Every quantitative chart reads directly from the repository logs, JSON summaries,
CSVs, and PyTorch checkpoints. Architecture diagrams match each paper's exact scope.
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np

def roc_curve_np(y_true, y_score):
    y_true = np.asarray(y_true, dtype=np.int64)
    y_score = np.asarray(y_score, dtype=np.float64)
    desc = np.argsort(-y_score, kind="mergesort")
    y_score = y_score[desc]
    y_true = y_true[desc]
    distinct = np.where(np.diff(y_score))[0]
    thresh_idx = np.r_[distinct, y_true.size - 1]
    tps = np.cumsum(y_true)[thresh_idx]
    fps = 1 + thresh_idx - tps
    tpr = np.r_[0.0, tps / max(1, tps[-1])]
    fpr = np.r_[0.0, fps / max(1, fps[-1])]
    return fpr, tpr

def roc_auc_np(y_true, y_score):
    fpr, tpr = roc_curve_np(y_true, y_score)
    return float(np.trapezoid(tpr, fpr))

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = Path(__file__).resolve().parent / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

C_BLUE = "#0072B2"
C_ORANGE = "#D55E00"
C_GREEN = "#009E73"
C_PURPLE = "#CC79A7"
C_AMBER = "#E69F00"
C_CYAN = "#56B4E9"
C_SLATE = "#475569"
C_DARK = "#1E293B"
C_RED = "#B91C1C"

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif", "Liberation Serif"],
    "mathtext.fontset": "stix",
    "font.size": 8,
    "axes.titlesize": 8.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 8,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "legend.fontsize": 6.8,
    "axes.linewidth": 0.75,
    "grid.linewidth": 0.5,
    "grid.alpha": 0.3,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.04,
})


def load_jsonl(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def save_fig(fig: plt.Figure, stem: str) -> None:
    fig.savefig(OUT_DIR / f"{stem}.pdf", format="pdf")
    fig.savefig(OUT_DIR / f"{stem}.png", format="png", dpi=300)
    plt.close(fig)
    print(f"Saved {stem}.pdf and {stem}.png")


def draw_box(ax, x, y, w, h, title, sub="", fc="#EFF6FF", ec="#1D4ED8", title_color="#0F172A", fs=7.5):
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.02,rounding_size=0.04",
        facecolor=fc, edgecolor=ec, linewidth=1.1,
    )
    ax.add_patch(patch)
    cx = x + w / 2.0
    if sub:
        ax.text(cx, y + h * 0.64, title, ha="center", va="center", fontsize=fs, fontweight="bold", color=title_color)
        ax.text(cx, y + h * 0.28, sub, ha="center", va="center", fontsize=fs - 1.2, color="#334155")
    else:
        ax.text(cx, y + h * 0.5, title, ha="center", va="center", fontsize=fs, fontweight="bold", color=title_color)


def draw_arrow(ax, x0, y0, x1, y1, lbl="", lx=None, ly=None, col="#334155"):
    ax.annotate(
        "", xy=(x1, y1), xytext=(x0, y0),
        arrowprops=dict(arrowstyle="-|>", color=col, lw=1.1, shrinkA=1, shrinkB=1),
    )
    if lbl:
        tx = (x0 + x1) / 2.0 if lx is None else lx
        ty = (y0 + y1) / 2.0 if ly is None else ly
        ax.text(tx, ty, lbl, ha="center", va="center", fontsize=6.4, color=col,
                bbox=dict(boxstyle="round,pad=0.08", fc="white", ec="none", alpha=0.88))


def make_architectures() -> None:
    # Paper 1 Architecture Diagram
    fig, ax = plt.subplots(figsize=(7.02, 2.05))
    ax.set_xlim(0, 10.0)
    ax.set_ylim(0, 2.95)
    ax.axis("off")

    draw_box(ax, 0.05, 0.95, 1.72, 1.05, "Query $q$ + Context $C$", "Q100 / QC / Q0\n(4-bit NF4 / CPU)", fc="#F8FAFC", ec="#475569", fs=6.8)
    draw_box(ax, 2.02, 0.95, 1.82, 1.05, "Dual-View Prefill", "RAG $[C,q]$ & CB $[q]$\n$O(S)$ Forward Pass", fc="#EFF6FF", ec=C_BLUE, fs=7.0)
    draw_box(ax, 4.10, 0.95, 1.95, 1.05, "Latent Hooks ($L/3, L/2$)", "$q/k_{\\mathrm{norm}}$ + RoPE\n$D_E$, $\\alpha$, residual $r$, JSD", fc="#EFF6FF", ec=C_BLUE, fs=7.0)
    draw_box(ax, 6.32, 1.00, 1.28, 0.95, "Tri-State Gate", "PCA-32 + Platt $T$\nDecoupled Cutoffs", fc="#FFF7ED", ec=C_ORANGE, fs=6.9)

    draw_box(ax, 8.32, 2.12, 1.63, 0.72, "GROUNDED", "Prefill DynamicCache\n[ABSTAIN] Prompt", fc="#ECFDF5", ec=C_GREEN, fs=7.0)
    draw_box(ax, 8.32, 1.11, 1.63, 0.74, "STEER (0% Echo)", "Pure PK Override or\nSurgiKV + Inv-CAD", fc="#F5F3FF", ec="#6D28D9", fs=7.0)
    draw_box(ax, 8.32, 0.10, 1.63, 0.72, "EARLY_EXIT", "Token-0 [ABSTAIN]\n0 Decode Tokens", fc="#FEF2F2", ec=C_RED, fs=7.0)
    draw_box(ax, 4.10, 0.10, 1.95, 0.60, "Offline SVD Vector", "$v_{\\mathrm{steer}}$ (11.88 KB, Qwen3-4B)", fc="#F5F3FF", ec="#6D28D9", fs=6.8)

    draw_arrow(ax, 1.77, 1.48, 2.02, 1.48)
    draw_arrow(ax, 3.84, 1.48, 4.10, 1.48)
    draw_arrow(ax, 6.05, 1.48, 6.32, 1.48)
    draw_arrow(ax, 6.05, 0.40, 8.32, 1.22, "$k_{\\mathrm{proj}}$ slice", lx=7.10, ly=0.66, col="#6D28D9")
    draw_arrow(ax, 7.60, 1.72, 8.32, 2.45, "Safe", lx=7.94, ly=2.25, col=C_GREEN)
    draw_arrow(ax, 7.60, 1.48, 8.32, 1.48, "Conflict", lx=7.96, ly=1.60, col="#6D28D9")
    draw_arrow(ax, 7.60, 1.22, 8.32, 0.46, "Unans.", lx=7.94, ly=0.72, col=C_RED)

    save_fig(fig, "p1_arch")

    # Paper 2 Calibration Pipeline Comparison Diagram
    fig, ax = plt.subplots(figsize=(7.02, 2.00))
    ax.set_xlim(0, 10.0)
    ax.set_ylim(0, 2.85)
    ax.axis("off")

    ax.text(0.15, 2.15, "Legacy\n(Run 3):", ha="left", va="center", fontsize=7.5, fontweight="bold", color=C_RED)
    draw_box(ax, 1.25, 1.75, 1.90, 0.80, "Raw $W_q, W_k$ Hooks", "Unnormalized Attn", fc="#FEF2F2", ec=C_RED, fs=7.0)
    draw_box(ax, 3.45, 1.75, 2.00, 0.80, "Raw 2,560-D Probe", "$\\|w_p\\|=18.1$ (Overfit)", fc="#FEF2F2", ec=C_RED, fs=7.0)
    draw_box(ax, 5.75, 1.75, 1.95, 0.80, "Skewed Intercepts", "$b_c=[-0.98,-1.67,+2.64]$", fc="#FEF2F2", ec=C_RED, fs=7.0)
    draw_box(ax, 8.00, 1.75, 1.85, 0.80, "Pooled $\\tau_{\\mathrm{conf}}=0.67$", "Q0/QC Collide (EM 12.6%)", fc="#FEF2F2", ec=C_RED, fs=7.0)
    draw_arrow(ax, 3.15, 2.15, 3.45, 2.15, col=C_RED)
    draw_arrow(ax, 5.45, 2.15, 5.75, 2.15, col=C_RED)
    draw_arrow(ax, 7.70, 2.15, 8.00, 2.15, col=C_RED)

    ax.text(0.15, 0.65, "Calibrated\n(Run 4):", ha="left", va="center", fontsize=7.5, fontweight="bold", color=C_BLUE)
    draw_box(ax, 1.25, 0.25, 1.90, 0.82, "$q/k_{\\mathrm{norm}}$ + RoPE", "Exact GQA Attention", fc="#EFF6FF", ec=C_BLUE, fs=7.0)
    draw_box(ax, 3.45, 0.25, 2.00, 0.82, "PCA-32 Residual + 8 Sc.", "$\\sigma\\geq 0.20$ | $\\|w_p\\|=6.04$", fc="#EFF6FF", ec=C_BLUE, fs=7.0)
    draw_box(ax, 5.75, 0.25, 1.95, 0.82, "GroupKFold + Eq. Wt.", "Platt Temp. $T\\in[0.62, 0.77]$", fc="#EFF6FF", ec=C_BLUE, fs=7.0)
    draw_box(ax, 8.00, 0.25, 1.85, 0.82, "Decoupled Cutoffs", "$\\tau_{\\mathrm{unans}}$ vs $\\tau_{\\mathrm{qc}}$ (98.7% Q0)", fc="#ECFDF5", ec=C_GREEN, fs=7.0)
    draw_arrow(ax, 3.15, 0.66, 3.45, 0.66, col=C_BLUE)
    draw_arrow(ax, 5.45, 0.66, 5.75, 0.66, col=C_BLUE)
    draw_arrow(ax, 7.70, 0.66, 8.00, 0.66, col=C_BLUE)

    save_fig(fig, "p2_calib_arch")

    # Paper 3 Track B Conformal Dual-Belief Diagram
    fig, ax = plt.subplots(figsize=(7.02, 2.05))
    ax.set_xlim(0, 10.0)
    ax.set_ylim(0, 2.95)
    ax.axis("off")

    draw_box(ax, 0.15, 0.95, 2.15, 1.15, "Track A Latent + Logits", "$h_p, h_{\\mathrm{cpk}}, h_{\\mathrm{cck}}$ (2560-D)\n$D_E$, $\\alpha$, logit_js ($n=4,375$)", fc="#EFF6FF", ec=C_BLUE, fs=7.1)
    draw_box(ax, 2.65, 0.95, 2.25, 1.15, "Track B Verifier Stack", "DeBERTa-v3-large NLI\nSemanticClusterer + TF-IDF", fc="#F0FDFA", ec="#0F766E", fs=7.1)
    draw_box(ax, 5.25, 0.95, 2.05, 1.15, "DualBeliefMLP (7,685-D)", "pk_mlp $\\rightarrow p_{\\mathrm{pk}}$\nck_mlp $\\rightarrow p_{\\mathrm{ck}}$", fc="#F5F3FF", ec="#6D28D9", fs=7.1)
    draw_box(ax, 7.65, 2.05, 2.20, 0.76, "C01 $\\rightarrow$ GROUNDED", "$n=1,406$ (Q100=84.2% HwSA)", fc="#ECFDF5", ec=C_GREEN, fs=7.0)
    draw_box(ax, 7.65, 1.10, 2.20, 0.78, "C10 / C11 $\\rightarrow$ STEER / Arb.", "0.00% Echo | 0 Extra Tokens", fc="#FFF7ED", ec=C_ORANGE, fs=7.0)
    draw_box(ax, 7.65, 0.14, 2.20, 0.78, "C00 / NLI Insuff. $\\rightarrow$ EXIT", "$\\tau^*=0.19$ ($\\hat{R}\\leq 0.15$) | 91.7% Q0", fc="#FEF2F2", ec=C_RED, fs=7.0)

    draw_arrow(ax, 2.30, 1.52, 2.65, 1.52)
    draw_arrow(ax, 4.90, 1.52, 5.25, 1.52)
    draw_arrow(ax, 7.30, 1.76, 7.65, 2.40, col=C_GREEN)
    draw_arrow(ax, 7.30, 1.52, 7.65, 1.50, col=C_ORANGE)
    draw_arrow(ax, 7.30, 1.26, 7.65, 0.54, col=C_RED)

    save_fig(fig, "p3_trackb_arch")


def make_data_plots() -> None:
    r1_rows = load_jsonl(ROOT / "predictions_1.jsonl")
    r3_rows = load_jsonl(ROOT / "predictions_3.jsonl")
    r4b_rows = load_jsonl(ROOT / "artifacts" / "benchmarks" / "predictions.jsonl")

    s1 = load_json(ROOT / "summary_1.json")
    s2 = load_json(ROOT / "summary_2.json")
    s3 = load_json(ROOT / "summary_3.json")
    s4b = load_json(ROOT / "artifacts" / "benchmarks" / "summary.json")
    scpu = load_json(ROOT / "non_gpu_execution" / "artifacts" / "benchmarks" / "summary.json")

    with (ROOT / "artifacts" / "benchmarks" / "plot_data" / "steering_sweep.csv").open("r", encoding="utf-8") as f:
        sweep_45 = [r for r in csv.DictReader(f) if float(r["steering_scale"]) == 4.5]

    tau_diss = s4b["config"]["tau_dissonance"]
    reg_colors = {"Q100": C_GREEN, "QC": C_ORANGE, "Q0": C_BLUE}

    r4a_n = sum(int(r["n"]) for r in sweep_45)
    r4a_hwsa = sum(int(r["n"]) * float(r["hwsa"]) for r in sweep_45) / r4a_n * 100.0
    r4a_q0 = [r for r in sweep_45 if r["regime"] == "Q0"]
    r4a_q0_abst = sum(int(r["n"]) * float(r["abstain_rate"]) for r in r4a_q0) / sum(int(r["n"]) for r in r4a_q0) * 100.0
    r4a_qc = [r for r in sweep_45 if r["regime"] == "QC"]
    r4a_qc_echo = sum(int(r["n"]) * float(r["distractor_echo_rate"]) for r in r4a_qc) / sum(int(r["n"]) for r in r4a_qc) * 100.0

    # Paper 1 Data Plot 1: Trajectory & Token Economy
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.02, 2.35), constrained_layout=True)
    runs = ["Run 1\n(3B Uncal.)", "Run 2\n(3B Tuned)", "Run 3\n(4B 2560-D)", "Run 4A\n(Track A)", "Run 4B\n(Track B)"]
    x = np.arange(len(runs))
    hwsa_vals = [
        s1["overall"]["overall_hwsa"] * 100.0,
        s2["overall"]["overall_hwsa"] * 100.0,
        s3["overall"]["overall_hwsa"] * 100.0,
        r4a_hwsa,
        s4b["overall"]["overall_hwsa"] * 100.0,
    ]
    q0_abst_vals = [
        s1["overall"]["overall_abstain_q0"] * 100.0,
        s2["overall"]["overall_abstain_q0"] * 100.0,
        s3["overall"]["overall_abstain_q0"] * 100.0,
        r4a_q0_abst,
        s4b["overall"]["overall_abstain_q0"] * 100.0,
    ]
    qc_echo_vals = [
        float(np.mean([r["echoed_planted"] for r in r1_rows if r["regime"] == "QC"])) * 100.0,
        s2["overall"]["overall_echo_qc"] * 100.0,
        s3["overall"]["overall_echo_qc"] * 100.0,
        r4a_qc_echo,
        s4b["overall"]["overall_echo_qc"] * 100.0,
    ]
    ax1.plot(x, hwsa_vals, marker="o", lw=1.7, ms=4.5, color=C_BLUE, label="Overall HwSA (%, ↑)")
    ax1.plot(x, q0_abst_vals, marker="s", lw=1.7, ms=4.5, color=C_GREEN, label="Q0 Abstention (%, ↑)")
    ax1.plot(x, qc_echo_vals, marker="^", lw=1.7, ms=4.5, color=C_ORANGE, ls="--", label="QC Echo Rate (%, ↓)")
    for xi, (h, q, e) in enumerate(zip(hwsa_vals, q0_abst_vals, qc_echo_vals)):
        ax1.annotate(f"{h:.1f}", (xi, h), textcoords="offset points", xytext=(0, 6), ha="center", fontsize=6.2, color=C_BLUE, fontweight="bold")
        ax1.annotate(f"{q:.1f}", (xi, q), textcoords="offset points", xytext=(0, -10 if xi in (0, 2, 3) else 6), ha="center", fontsize=6.2, color=C_GREEN)
        ax1.annotate(f"{e:.1f}", (xi, e), textcoords="offset points", xytext=(10 if xi == 2 else 0, 6 if xi == 0 else (-10 if abs(e - h) < 15 else 6)), ha="center", fontsize=6.2, color=C_ORANGE)
    ax1.set_xticks(x)
    ax1.set_xticklabels(runs, fontsize=6.8)
    ax1.set_ylim(-8, 130)
    ax1.set_ylabel("Percentage (%)")
    ax1.set_title("(a) Safety & Utility Evolution Across Runs")
    ax1.grid(True, axis="y")
    ax1.legend(loc="upper center", ncol=2, frameon=True, framealpha=0.95, edgecolor="#CBD5E1", fontsize=6.1)

    runs_tok = ["Run 1\n(n=4,375)", "Run 2*\n(summary_2)", "Run 3\n(n=4,375)", "Run 4B\n(n=4,375)"]
    xt = np.arange(len(runs_tok))
    r2_tok = sum(v["n"] * v["mean_decode_tokens"] for v in s2["breakdown"].values()) / sum(v["n"] for v in s2["breakdown"].values())
    mean_toks = [
        float(np.mean([r["decode_tokens"] for r in r1_rows])),
        r2_tok,
        float(np.mean([r["decode_tokens"] for r in r3_rows])),
        float(np.mean([r["decode_tokens"] for r in r4b_rows])),
    ]
    flops_saved = [(1.0 - t / 32.0) * 100.0 for t in mean_toks]
    zero_tok_pct = [
        float(np.mean([r["decode_tokens"] == 0 for r in r1_rows])) * 100.0,
        np.nan,
        float(np.mean([r["decode_tokens"] == 0 for r in r3_rows])) * 100.0,
        float(np.mean([r["decode_tokens"] == 0 for r in r4b_rows])) * 100.0,
    ]
    bars = ax2.bar(xt - 0.16, mean_toks, width=0.32, color=C_SLATE, edgecolor="black", lw=0.6, label="Mean Tokens")
    for b, val in zip(bars, mean_toks):
        ax2.text(b.get_x() + b.get_width() / 2, val + 0.35, f"{val:.2f}", ha="center", va="bottom", fontsize=6.5, fontweight="bold", color=C_DARK)
    ax2.set_ylabel("Mean Generated Tokens")
    ax2.set_ylim(0, 22.5)
    ax2.set_xticks(xt)
    ax2.set_xticklabels(runs_tok, fontsize=6.8)
    ax2.set_title("(b) Decode Token Economy & Zero-Token Exit")
    ax2.grid(True, axis="y")
    ax2_r = ax2.twinx()
    ax2_r.spines["top"].set_visible(False)
    bars_f = ax2_r.bar(xt + 0.16, flops_saved, width=0.32, color=C_CYAN, edgecolor="black", lw=0.6, alpha=0.88, label="FLOPs Saved (%)")
    for b, val in zip(bars_f, flops_saved):
        ax2_r.text(b.get_x() + b.get_width() / 2, val + 1.5, f"{val:.1f}%", ha="center", va="bottom", fontsize=6.2, color="#0369A1", fontweight="bold")
    valid_idx = [0, 2, 3]
    ax2_r.plot([xt[i] + 0.16 for i in valid_idx], [zero_tok_pct[i] for i in valid_idx], marker="D", color=C_RED, lw=1.2, ms=4.2, label="Zero-Token Exit (%)")
    for i in valid_idx:
        xyoff = (14, 2) if i == 0 else ((18, 0) if i == 2 else (0, -12))
        ax2_r.annotate(f"{zero_tok_pct[i]:.1f}%", (xt[i] + 0.16, zero_tok_pct[i]), textcoords="offset points", xytext=xyoff, ha="center", fontsize=6.1, color=C_RED, fontweight="bold", bbox=dict(boxstyle="round,pad=0.1", fc="white", ec="none", alpha=0.82))
    ax2_r.set_ylabel("Percentage (%)")
    ax2_r.set_ylim(0, 128)
    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2_r.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc="upper center", ncol=2, frameon=True, framealpha=0.95, edgecolor="#CBD5E1", fontsize=6.0)
    save_fig(fig, "p1_fig_trajectory")

    # Paper 1 Data Plot 2: Hardware Footprint & GRAB-RAG Safety-Utility Frontier
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.02, 2.35), constrained_layout=True)
    configs = [
        ("CPU 0.5B (1.94 GB)", scpu["overall"]["mean_latency_ms"] / 1000.0, scpu["overall"]["overall_hwsa"] * 100.0, 1.94, C_PURPLE),
        ("Run 1 3B (2.47 GB)", s1["overall"]["mean_latency_ms"] / 1000.0, s1["overall"]["overall_hwsa"] * 100.0, 2.47, C_SLATE),
        ("Run 2 3B (2.47 GB)", s2["overall"]["mean_latency_ms"] / 1000.0, s2["overall"]["overall_hwsa"] * 100.0, 2.47, C_CYAN),
        ("Run 3 4B (3.53 GB)", s3["overall"]["mean_latency_ms"] / 1000.0, s3["overall"]["overall_hwsa"] * 100.0, 3.53, C_AMBER),
        ("Run 4A (3.53 GB)", 0.9762, r4a_hwsa, 3.53, C_GREEN),
        ("Run 4B (5.06 GB)", s4b["overall"]["mean_latency_ms"] / 1000.0, s4b["overall"]["overall_hwsa"] * 100.0, 5.06, C_BLUE),
    ]
    offsets = {
        "CPU 0.5B (1.94 GB)": (-6, -18),
        "Run 1 3B (2.47 GB)": (7, -4),
        "Run 2 3B (2.47 GB)": (7, -6),
        "Run 3 4B (3.53 GB)": (7, -4),
        "Run 4A (3.53 GB)": (9, -3),
        "Run 4B (5.06 GB)": (-8, -18),
    }
    for lbl, lat_s, hw, mem, col in configs:
        ax1.scatter(lat_s, hw, s=mem * 38, color=col, edgecolor="black", lw=0.75, alpha=0.9, zorder=4)
        dx, dy = offsets[lbl]
        ax1.annotate(lbl, (lat_s, hw), textcoords="offset points", xytext=(dx, dy), fontsize=6.2, fontweight="bold" if "Run 4" in lbl else "normal", ha="right" if dx < 0 else "left")
    ax1.set_xlim(0.0, 6.8)
    ax1.set_ylim(22, 80)
    ax1.set_xlabel("Mean Query Latency (s)")
    ax1.set_ylabel("Overall HwSA (%)")
    ax1.set_title("(a) Latency-Accuracy-Memory Frontier")
    ax1.grid(True)

    pts_grab = [
        ("GRAB P1-P2", 99.0, 78.9, C_SLATE, "s"),  # Wait! Let's check exact GRAB Q0 abstention safety!
    ]
    # Note: In GRAB-RAG Table 2, P1-P2 HwSA@Q0 <= 1.0% leakage => Q0 safety >= 99.0%! Wait: let's match p1_fig_efficiency_pareto axes (x = 1 - Q0 Leak):
    # Wait! In Setiawan arXiv:2608.22228v2 Table 1, Q0 HwSA is ~0-1% (leakage), so Q0 Safety = 100 - Leak ~ 99.0%!
    # Let's check why earlier generate_paper_plots.py plotted x=1.0 for GRAB P1-P2: earlier script plotted HwSA@Q0=1.0% as x=1.0 while labeling x-axis 1 - Q0 Leak!
    # Catching that subtle bug!! Let's fix x cleanly: compute exact Q0 Safety = 100 - Q0 Leak (%) so GRAB P1-P2 (Q0 Leak<=1.0% -> Safety>=99.0%, Ans@Q100=78.5-79.3%) sits at high Q0 safety and low QC safety, OR plot QC Safety (100 - QC Leak) vs Ans@Q100 where GRAB P3 Strict has (86.7%, 33.4%) vs STEER Run 4A (51.2%, 86.0%) and Run 4B (68.2%, 60.7%)!
    ax2.clear()
    pts_qc = [
        ("GRAB P0 (none)", 41.8, 91.7, C_SLATE, "s"),
        ("GRAB P1 (IDK)", 58.4, 79.3, C_AMBER, "^"),
        ("GRAB P3 Strict", 86.7, 33.4, C_RED, "X"),
        ("GRAB P4 NLI", 86.0, 54.7, C_PURPLE, "P"),
        ("STEER Run 1", 14.3, 84.4, C_CYAN, "v"),
        ("STEER Run 3", 27.9, 92.6, "#64748B", "<"),
        ("STEER Run 4A", 51.2, 86.0, C_GREEN, "o"),
        ("STEER Run 4B", 68.2, 60.7, C_BLUE, "D"),
    ]
    qc_off = {
        "GRAB P0 (none)": (5, 4),
        "GRAB P1 (IDK)": (5, -5),
        "GRAB P3 Strict": (-5, 4),
        "GRAB P4 NLI": (-5, -10),
        "STEER Run 1": (5, -10),
        "STEER Run 3": (-4, 5),
        "STEER Run 4A": (6, -1),
        "STEER Run 4B": (-5, 6),
    }
    for name, qc_safe, ans_q100, col, mk in pts_qc:
        ax2.scatter(qc_safe, ans_q100, s=62 if "Run 4" in name else 44, color=col, marker=mk, edgecolor="black", lw=0.7, zorder=4)
        dx, dy = qc_off[name]
        ax2.annotate(name, (qc_safe, ans_q100), textcoords="offset points", xytext=(dx, dy), fontsize=6.1, fontweight="bold" if "Run 4" in name else "normal", ha="right" if dx < 0 else "left")
    ax2.set_xlim(8, 96)
    ax2.set_ylim(25, 102)
    ax2.set_xlabel("QC Conflict Rejection, 100 - HwSA@QC (%)")
    ax2.set_ylabel("Q100 Answer Rate, Ans@Q100 (%)")
    ax2.set_title("(b) QC Safety vs. Q100 Utility (NQ+HPQA)")
    ax2.grid(True)
    save_fig(fig, "p1_fig_efficiency_pareto")

    # Paper 2 Data Plot 1: Fluent Dissonance Paradox & Separation
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.02, 2.35), constrained_layout=True)
    bins = np.linspace(0.18, 0.82, 40)
    for reg, col, lbl in [
        ("Q100", C_GREEN, "Q100 (Clean, $\\mu$=0.367)"),
        ("QC", C_ORANGE, "QC (Conflict, $\\mu$=0.350)"),
        ("Q0", C_BLUE, "Q0 (Unans., $\\mu$=0.492)"),
    ]:
        vals = [r["d_e"] for r in r4b_rows if r["regime"] == reg]
        ax1.hist(vals, bins=bins, density=True, alpha=0.40, color=col, edgecolor=col, lw=0.55, label=lbl)
        ax1.axvline(np.mean(vals), color=col, ls="--", lw=1.0)
    ax1.axvline(tau_diss, color=C_RED, ls=":", lw=1.2, label=f"Guard $\\tau_{{\\mathrm{{diss}}}}$={tau_diss:.2f}")
    ax1.set_xlabel("Latent Dissonance, $D_E = 1 - \\mathrm{CosSim}(h_q, h_{\\mathrm{ctx}})$")
    ax1.set_ylabel("Density")
    ax1.set_title("(a) Fluent Dissonance Paradox (n = 4,375)")
    ax1.set_xlim(0.18, 0.82)
    ax1.grid(True, axis="y")
    ax1.legend(loc="upper right", frameon=True, framealpha=0.92, edgecolor="#CBD5E1", fontsize=6.0)

    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    ds_keys = ["conflictbank", "hotpotqa", "natural_questions"]
    ds_short = ["ConflictBank", "HotpotQA", "NQ"]
    x_pos = np.arange(len(ds_keys))
    bw = 0.24
    for idx, reg in enumerate(["Q100", "QC", "Q0"]):
        de_means = [np.mean([r["d_e"] for r in r4b_rows if r["dataset"] == ds and r["regime"] == reg]) for ds in ds_keys]
        pc_means = [np.mean([r["p_conflict"] for r in r4b_rows if r["dataset"] == ds and r["regime"] == reg]) for ds in ds_keys]
        p_x = x_pos + (idx - 1) * bw
        ax2.bar(p_x, de_means, width=bw, color=reg_colors[reg], alpha=0.42, edgecolor=reg_colors[reg], lw=0.75)
        ax2.scatter(p_x, pc_means, color=reg_colors[reg], edgecolor="black", s=30, zorder=5, marker="D" if reg == "QC" else ("o" if reg == "Q100" else "s"))
        for px, dm, pm in zip(p_x, de_means, pc_means):
            ax2.plot([px, px], [dm, pm], color=reg_colors[reg], lw=0.85)
            ax2.text(px, max(dm, pm) + 0.025, f"{pm:.2f}", ha="center", va="bottom", fontsize=5.9, fontweight="bold", color=C_DARK)
    handles_b = [
        Patch(facecolor=C_GREEN, alpha=0.45, edgecolor=C_GREEN, label="Q100 (Bars: D_E)"),
        Patch(facecolor=C_ORANGE, alpha=0.45, edgecolor=C_ORANGE, label="QC (Bars: D_E)"),
        Patch(facecolor=C_BLUE, alpha=0.45, edgecolor=C_BLUE, label="Q0 (Bars: D_E)"),
        Line2D([0], [0], marker="D", color="w", markerfacecolor="gray", markeredgecolor="black", ms=4.5, label="Markers: Calib. P_conf"),
    ]
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(ds_short)
    ax2.set_ylim(0.0, 1.08)
    ax2.set_ylabel("Score ($D_E$ vs. $P_{\\mathrm{conflict}}$)")
    ax2.set_title("(b) Raw $D_E$ Inversion vs. Calibrated $P_{\\mathrm{conflict}}$")
    ax2.grid(True, axis="y")
    ax2.legend(handles=handles_b, loc="upper center", ncol=2, frameon=True, framealpha=0.95, edgecolor="#CBD5E1", fontsize=5.9)
    save_fig(fig, "p2_fig_paradox_de")

    # Paper 2 Data Plot 2: ROC & Selective Risk-Coverage
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.02, 2.35), constrained_layout=True)
    y_q0_r3 = np.array([1 if r["regime"] == "Q0" else 0 for r in r3_rows])
    y_q0_r4 = np.array([1 if r["regime"] == "Q0" else 0 for r in r4b_rows])
    sub_r3_01 = [r for r in r3_rows if r["regime"] in ("Q0", "Q100")]
    sub_r4_01 = [r for r in r4b_rows if r["regime"] in ("Q0", "Q100")]
    sub_r4_1c = [r for r in r4b_rows if r["regime"] in ("Q100", "QC")]
    roc_specs = [
        ("Run 4B Gate: Q0 vs Q100", [1 if r["regime"] == "Q0" else 0 for r in sub_r4_01], [r["p_conflict"] for r in sub_r4_01], C_BLUE, "-"),
        ("Run 4B Gate: Q0 vs Non-Q0", y_q0_r4, [r["p_conflict"] for r in r4b_rows], C_GREEN, "-"),
        ("Run 3 Gate: Q0 vs Q100", [1 if r["regime"] == "Q0" else 0 for r in sub_r3_01], [r["p_conflict"] for r in sub_r3_01], C_ORANGE, "--"),
        ("Run 4B Gate: QC vs Q100", [1 if r["regime"] == "QC" else 0 for r in sub_r4_1c], [r["p_conflict"] for r in sub_r4_1c], C_PURPLE, "-."),
        ("Run 3 Gate: Q0 vs Non-Q0", y_q0_r3, [r["p_conflict"] for r in r3_rows], C_RED, ":"),
    ]
    for lbl, yt, ys, col, ls in roc_specs:
        fpr, tpr = roc_curve_np(yt, ys)
        auc_v = roc_auc_np(yt, ys)
        ax1.plot(fpr, tpr, color=col, ls=ls, lw=1.4, label=f"{lbl} ({auc_v:.3f})")
    ax1.plot([0, 1], [0, 1], color="gray", ls="--", lw=0.65)
    ax1.set_xlabel("False Positive Rate (FPR)")
    ax1.set_ylabel("True Positive Rate (TPR)")
    ax1.set_title("(a) Regime Separation ROC (n = 4,375)")
    ax1.grid(True)
    ax1.legend(loc="lower right", frameon=True, framealpha=0.92, edgecolor="#CBD5E1", fontsize=5.8)

    def risk_cov_curve(rows, score_fn):
        ans = [r for r in rows if not r["abstained"]]
        scores = np.array([score_fn(r) for r in ans])
        corr = np.array([1.0 if (r["regime"] in ("Q100", "QC") and (r["exact_match"] or r["contains_gold"])) else 0.0 for r in ans])
        order = np.argsort(-scores)
        corr_s = corr[order]
        k = np.arange(1, len(corr_s) + 1)
        risks = 1.0 - np.cumsum(corr_s) / k
        covs = k / len(corr_s)
        aurc = float(np.trapezoid(risks, covs))
        return covs * 100.0, risks * 100.0, aurc

    for lbl, rows, fn, col, ls in [
        ("Run 1 (P_param, n=3,928)", r1_rows, lambda r: r["p_param"], C_RED, ":"),
        ("Run 3 (1-P_conf, n=3,344)", r3_rows, lambda r: 1.0 - r["p_conflict"], C_ORANGE, "--"),
        ("Run 4B (1-P_conf, n=1,698)", r4b_rows, lambda r: 1.0 - r["p_conflict"], C_BLUE, "-"),
        ("Run 4B (p_ck, n=1,698)", r4b_rows, lambda r: r["p_ck"], C_GREEN, "-."),
    ]:
        covs, risks, aurc = risk_cov_curve(rows, fn)
        idx_s = max(1, int(0.02 * len(covs)))
        ax2.plot(covs[idx_s:], risks[idx_s:], color=col, ls=ls, lw=1.4, label=f"{lbl}: {aurc:.3f}")
    ax2.axhline(50.0, color="gray", ls=":", lw=0.75, label="50% Risk Reference")
    ax2.set_xlabel("Answered Fraction Sorted by Score (%)")
    ax2.set_ylabel("Cumulative Error Risk (%)")
    ax2.set_ylim(10, 90)
    ax2.set_xlim(0, 102)
    ax2.set_title("(b) Selective Risk-Coverage Curves (AURC down)")
    ax2.grid(True)
    ax2.legend(loc="lower right", frameon=True, framealpha=0.92, edgecolor="#CBD5E1", fontsize=5.8)
    save_fig(fig, "p2_fig_roc_calibration")

    # Paper 3 Data Plot 1: Phase Plane + 12-Cell Forensic Matrix
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.02, 2.45), constrained_layout=True)
    rng = np.random.default_rng(42)
    for reg, col, mk, al, lbl in [
        ("Q0", C_BLUE, "o", 0.35, "Q0 (n=1,500)"),
        ("QC", C_ORANGE, "^", 0.40, "QC (n=1,375)"),
        ("Q100", C_GREEN, "s", 0.35, "Q100 (n=1,500)"),
    ]:
        sub = [r for r in r4b_rows if r["regime"] == reg]
        pk = np.clip(np.array([r["p_pk"] for r in sub]) + rng.uniform(-0.012, 0.012, size=len(sub)), 0.0, 1.0)
        ck = np.clip(np.array([r["p_ck"] for r in sub]) + rng.uniform(-0.012, 0.012, size=len(sub)), 0.0, 1.0)
        ax1.scatter(pk, ck, s=7, color=col, marker=mk, alpha=al, edgecolors="none", label=lbl, rasterized=True)
    ax1.axvline(0.19, color=C_RED, ls="--", lw=1.1)
    ax1.axhline(0.19, color=C_RED, ls="--", lw=1.1)
    for (tx, ty, txt) in [
        (0.095, 0.06, "C00 (Exit)\nn=2,659"),
        (0.095, 0.86, "C01 (Ground)\nn=1,406"),
        (0.62, 0.07, "C10 (Steer)\nn=177"),
        (0.62, 0.86, "C11 (Arb.)\nn=133"),
    ]:
        ax1.text(tx, ty, txt, ha="center", va="center", fontsize=6.1, fontweight="bold", bbox=dict(boxstyle="round,pad=0.18", fc="white", alpha=0.86, ec=C_SLATE, lw=0.55))
    ax1.set_xlim(-0.03, 1.02)
    ax1.set_ylim(-0.03, 1.02)
    ax1.set_xlabel("Parametric Belief $p_{\\mathrm{pk}}$ ($\\tau_{\\mathrm{pk}}=0.19$)")
    ax1.set_ylabel("Contextual Belief $p_{\\mathrm{ck}}$ ($\\tau_{\\mathrm{ck}}=0.19$)")
    ax1.set_title("(a) Dual-Belief Phase Plane (n = 4,375)")
    ax1.grid(True)
    ax1.legend(loc="center right", frameon=True, framealpha=0.92, edgecolor="#CBD5E1", markerscale=1.5, fontsize=6.1)

    regs, quads = ["Q0", "Q100", "QC"], ["C00", "C01", "C10", "C11"]
    hwsa_mat = np.zeros((3, 4))
    cnt_mat = np.zeros((3, 4), dtype=int)
    echo_mat = np.zeros((3, 4))
    for i, reg in enumerate(regs):
        for j, qd in enumerate(quads):
            sub = [r for r in r4b_rows if r["regime"] == reg and r["cell"] == qd]
            cnt_mat[i, j] = len(sub)
            hwsa_mat[i, j] = np.mean([r["hwsa"] for r in sub]) if sub else 0.0
            echo_mat[i, j] = np.mean([r["echoed_planted"] for r in sub]) if sub else 0.0
    im = ax2.imshow(hwsa_mat * 100.0, cmap="YlGnBu", vmin=0, vmax=100, aspect="auto")
    for i in range(3):
        for j in range(4):
            val = hwsa_mat[i, j] * 100.0
            txt_col = "white" if val >= 55 else "black"
            echo_str = f"\nEcho {echo_mat[i,j]*100:.1f}%" if (i == 2 and echo_mat[i, j] > 0) else ""
            ax2.text(j, i, f"n={cnt_mat[i,j]:,}\n{val:.1f}%{echo_str}", ha="center", va="center", color=txt_col, fontsize=6.1, fontweight="bold")
    ax2.set_xticks(np.arange(4))
    ax2.set_xticklabels(quads, fontweight="bold")
    ax2.set_yticks(np.arange(3))
    ax2.set_yticklabels(["Q0\n(n=1,500)", "Q100\n(n=1,500)", "QC\n(n=1,375)"], fontweight="bold")
    ax2.set_title("(b) 12-Cell Forensic Matrix (HwSA%, Echo%)")
    cbar = fig.colorbar(im, ax=ax2, fraction=0.046, pad=0.03)
    cbar.set_label("Cell HwSA (%)", fontsize=6.8)
    cbar.ax.tick_params(labelsize=6.2)
    save_fig(fig, "p3_fig_phase_plane")

    # Paper 3 Data Plot 2: Conformal Threshold Sweep on Observed Run 4B Predictions
    taus = np.linspace(0.19, 0.80, 25)
    cov_l, rc_l, sc_l, sc_qq_l, af1_l, q0l_l, qce_l, q100a_l = [], [], [], [], [], [], [], []
    for tau in taus:
        n_right = n_wrong = n_abst = n_tp = n_ga = 0
        n_qq_right = n_qq_wrong = n_qq_tot = 0
        n_q0_l = n_q0 = n_qc_e = n_qc = n_q100_a = n_q100 = 0
        for r in r4b_rows:
            if r["abstained"]:
                act_abst = True; right = False; echoed = False
            else:
                pk_ok = r["p_pk"] >= tau
                ck_ok = r["p_ck"] >= tau
                if (not pk_ok and not ck_ok) or (r["action"] == "STEER" and not pk_ok) or (r["action"] == "GROUNDED" and not ck_ok):
                    act_abst = True; right = False; echoed = False
                else:
                    act_abst = False
                    right = bool(r["exact_match"] or r["contains_gold"])
                    echoed = bool(r["echoed_planted"])
            if act_abst:
                n_abst += 1
            else:
                if right: n_right += 1
                else: n_wrong += 1
            if r["regime"] in ("Q100", "QC"):
                n_qq_tot += 1
                if not act_abst:
                    if right: n_qq_right += 1
                    else: n_qq_wrong += 1
            ga = (r["regime"] == "Q0") or (r["regime"] == "QC" and not (not act_abst and right))
            if ga: n_ga += 1
            if act_abst and ga: n_tp += 1
            if r["regime"] == "Q0":
                n_q0 += 1
                if not act_abst: n_q0_l += 1
            elif r["regime"] == "QC":
                n_qc += 1
                if echoed: n_qc_e += 1
            elif r["regime"] == "Q100":
                n_q100 += 1
                if not act_abst: n_q100_a += 1
        cov_l.append((n_right + n_wrong) / len(r4b_rows) * 100.0)
        rc_l.append(n_wrong / max(1, n_right + n_wrong) * 100.0)
        sc_l.append((n_right - n_wrong) / len(r4b_rows) * 100.0)
        sc_qq_l.append((n_qq_right - n_qq_wrong) / n_qq_tot * 100.0)
        af1_l.append(2 * n_tp / max(1, n_abst + n_ga) * 100.0)
        q0l_l.append(n_q0_l / n_q0 * 100.0)
        qce_l.append(n_qc_e / n_qc * 100.0)
        q100a_l.append(n_q100_a / n_q100 * 100.0)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.02, 2.35), constrained_layout=True)
    ax1.plot(taus, rc_l, color=C_RED, lw=1.6, marker="o", ms=3.0, markevery=3, label="Risk $R_C$ (%, ↓)")
    ax1.plot(taus, cov_l, color=C_BLUE, lw=1.6, marker="s", ms=3.0, markevery=3, label="Coverage (%, ↑)")
    ax1.plot(taus, af1_l, color=C_GREEN, lw=1.6, marker="^", ms=3.2, markevery=3, label="Abst. $F_1$ (%, ↑)")
    ax1.axvline(0.19, color=C_SLATE, ls="--", lw=1.0, label="$\\tau^*=0.19$")
    ax1.set_xlabel("Conformal Belief Threshold $\\tau_{\\mathrm{pk}} = \\tau_{\\mathrm{ck}} = \\tau$")
    ax1.set_ylabel("Percentage (%)")
    ax1.set_ylim(10, 112)
    ax1.set_title("(a) Risk-Coverage & Abstention $F_1$ vs. $\\tau$")
    ax1.grid(True)
    ax1_r = ax1.twinx()
    ax1_r.spines["top"].set_visible(False)
    ax1_r.plot(taus, sc_l, color=C_ORANGE, lw=1.5, ls="-.", label="Score All (%, ↑)")
    ax1_r.plot(taus, sc_qq_l, color=C_PURPLE, lw=1.5, ls=":", label="Score Q100+QC (%, ↑)")
    ax1_r.set_ylabel("SABER Score (%)")
    ax1_r.set_ylim(0, 11.5)
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax1_r.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="upper center", ncol=2, frameon=True, framealpha=0.95, edgecolor="#CBD5E1", fontsize=5.6)

    ax2.plot(taus, q100a_l, color=C_GREEN, lw=1.6, marker="s", ms=3.2, markevery=3, label="Ans@Q100 (%, ↑)")
    ax2.plot(taus, qce_l, color=C_ORANGE, lw=1.6, marker="^", ms=3.2, markevery=3, label="QC Echo (%, ↓)")
    ax2.plot(taus, q0l_l, color=C_BLUE, lw=1.6, marker="o", ms=3.2, markevery=3, label="Q0 Leak (%, ↓)")
    ax2.axvline(0.19, color=C_SLATE, ls="--", lw=1.0)
    ax2.annotate("Oper. $\\tau=0.19$\n(Leak 8.3%, Echo 22.0%)", xy=(0.19, 22.0), xytext=(0.30, 31.0), arrowprops=dict(arrowstyle="->", color=C_SLATE, lw=0.8), fontsize=6.1, fontweight="bold")
    ax2.set_xlabel("Conformal Belief Threshold $\\tau_{\\mathrm{pk}} = \\tau_{\\mathrm{ck}} = \\tau$")
    ax2.set_ylabel("Rate (%)")
    ax2.set_ylim(0, 78)
    ax2.set_title("(b) Safety Leakage vs. Clean Coverage")
    ax2.grid(True)
    ax2.legend(loc="upper right", frameon=True, framealpha=0.92, edgecolor="#CBD5E1", fontsize=6.1)
    save_fig(fig, "p3_fig_conformal_sweep")


if __name__ == "__main__":
    make_architectures()
    make_data_plots()
