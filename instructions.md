# STEER-RAG (SurgiKV) — GPU Execution & Evaluation Instructions

All source modules, isolated CUDA-enabled Python dependencies (`torch+cu128`, `transformers`, `bitsandbytes`, `accelerate`, `datasets`, `scikit-learn`, `tqdm`, `pytest`), `data_corpus/` benchmarks (`natural_questions`, `hotpotqa`, `conflictbank`, 500 records each), and `SABER-GRAB` calibration data are pre-staged on this USB drive.

Default backbone is **`Qwen/Qwen3-4B-Instruct-2507`** (`~3.5–4.2 GB` peak 4-bit NF4 VRAM, fitting inside a `4.0–4.5 GB` budget on `6–8 GB` RTX GPUs). Offline `Qwen/Qwen2.5-3B-Instruct` (`~2.47 GB` VRAM) remains cached in `.cache/huggingface/` and fully supported via `--model-name`.

> **Important:** Every command uses `$PROJECT_ROOT = (Get-Location).Path` so everything stays strictly inside your USB drive regardless of drive letter (`D:\`, `E:\`, `F:\`).

---

## 1. Open PowerShell in Project Root & Enforce Zero C-Drive Isolation

Open PowerShell in the `STEER-RAG` folder on your NVIDIA RTX GPU laptop (`6–8 GB` VRAM) and run:

```powershell
$PROJECT_ROOT = (Get-Location).Path

$env:HF_HOME = "$PROJECT_ROOT\.cache\huggingface"
$env:HF_HUB_CACHE = "$PROJECT_ROOT\.cache\huggingface\hub"
$env:TRANSFORMERS_CACHE = "$PROJECT_ROOT\.cache\huggingface\hub"
$env:HF_DATASETS_CACHE = "$PROJECT_ROOT\.cache\huggingface\datasets"
$env:TORCH_HOME = "$PROJECT_ROOT\.cache\torch"
$env:PIP_CACHE_DIR = "$PROJECT_ROOT\.cache\pip"
$env:TEMP = "$PROJECT_ROOT\.cache\tmp"
$env:TMP = "$PROJECT_ROOT\.cache\tmp"
$env:HF_HUB_DISABLE_SYMLINKS_WARNING = "1"

nvidia-smi
```

---

## 2. Activate & Verify Portable Virtual Environment

```powershell
& "$PROJECT_ROOT\venv\Scripts\Activate.ps1"
python -c "import torch, bitsandbytes, transformers; print('torch:', torch.__version__, 'transformers:', transformers.__version__, 'cuda:', torch.cuda.is_available(), 'gpu:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NONE')"
```

> **Note:** `venv\pyvenv.cfg` records the drive letter from when the venv was created. If switching drive letters or PCs, either run `python -m venv "$PROJECT_ROOT\venv" --upgrade` or update `home = ...` in `venv\pyvenv.cfg`.

---

## 3. Run Backward-Verification Unit & GPU NF4 Gates

Verify all upgraded modules (Qwen3 `q_norm`/`k_norm` & attention-pooled `h_ctx`, leak-free 314-pair SVD loader including `conflictbank-pilot10k`, 3-class `W_c` + closed-book `W_p` dual-view gate, Inverse-CAD contrastive `STEER`, and CSV exporters):

```powershell
python -m pytest tests/test_hooks.py tests/test_vector.py tests/test_kv_patcher.py tests/test_engine.py tests/test_pipeline_eval.py -v -rs
```

---

## 4. Run 3 Calibration & Evaluation Commands (`Qwen3-4B` + Engines 1–3)

Run 3 addresses all bottlenecks seen in Run 2 (`NQ/Q100` false exits, `ConflictBank/QC` echo, and `STEER` starvation):
- **LLM Upgrade (`4.0–4.5 GB` VRAM target):** `Qwen/Qwen3-4B-Instruct-2507` (`4.0B` tied params, higher factual recall).
- **Engine 1 (Attention-Filtered Context Pooling + 98th-Pct `D_E` Guard):** Filters noisy Wikipedia spans in `NQ/Q100` and prevents raw `D_E` from falsely overriding calibrated `W_c`.
- **Engine 2 (Closed-Book Dual-View Micro-Pass + 3-Class Gate):** Computes context-free `h_q_cb` for `W_p` (`P_param`), plus closed-book vs. RAG logit divergence (`logit_js`, `cb_entropy`, `top1_agree`), and separates `GROUNDED` (`0`), `CONFLICT/QC` (`1`), and `UNANSWERABLE/Q0` (`2`) trained on all `314` leak-free local pairs (including `conflictbank-pilot10k`, `TF-IDF` hard negatives, and noisy multi-chunk `Q100`).
- **Engine 3 (Inverse-CAD Contrastive `STEER`):** Suppresses planted context bias during `STEER` decode without touching `GROUNDED` or `EARLY_EXIT`.

### Step A — First-Time Model Download + Validation Scale Sweep (`~8 GB` model download to USB cache)
Ensure `~9–10 GB` free space on your USB drive for the one-time download of `Qwen/Qwen3-4B-Instruct-2507` into `.cache/huggingface/hub/`. Rebuilds `artifacts/v_steer_qwen3_4b.pt` and `artifacts/conflict_gate_qwen3_4b.pt`, sweeps `lambda in {1.5, 3.0, 4.5, 6.0}` on 50 samples per dataset/regime, and writes `artifacts/benchmarks/plot_data/steering_sweep.csv`:

```powershell
python run_pipeline.py --rebuild-artifacts --max-samples 50 --sweep-scales 1.5 3.0 4.5 6.0 --sweep-only
```

### Step B — Full Offline Run 3 Benchmark (`Qwen/Qwen3-4B-Instruct-2507`, `--local-files-only`)
Once Step A has cached the weights and calibrated artifacts (`v_steer_qwen3_4b.pt` and `conflict_gate_qwen3_4b.pt`), run the full `4,375`-query benchmark 100% offline (replace `4.5` with the best `lambda` seen in Step A if different):

```powershell
python run_pipeline.py --local-files-only --steering-scale 4.5
```

### Step C — Optional Zero-Download A/B Test on Cached `Qwen/Qwen2.5-3B-Instruct`
If you want to benchmark the new Engines 1–3 + 3-class calibration strictly offline **before** downloading `Qwen3-4B-Instruct-2507`:

```powershell
python run_pipeline.py --model-name Qwen/Qwen2.5-3B-Instruct --local-files-only --rebuild-artifacts --steering-scale 4.5
```

### Step D — Re-Export Plot CSVs from Existing Results (No GPU Needed)
```powershell
python run_pipeline.py --export-only
```

---

## 5. Chart-Ready Output Files (`artifacts/benchmarks/plot_data/`)

Every benchmark run writes both raw artifacts and tidy presentation CSVs (`artifacts/v_steer_qwen3_4b.pt`, `artifacts/conflict_gate_qwen3_4b.pt` for Qwen3-4B, or `*_qwen3b.pt` for Qwen2.5-3B):

| File | Purpose / Chart Types | Key Columns |
| :--- | :--- | :--- |
| `artifacts/v_steer_qwen3_4b.pt` | Contrastive SVD steering vector (`< 15 KB`) | `(2560,)` unit-norm vector |
| `artifacts/conflict_gate_qwen3_4b.pt` | Closed-book `W_p` + 3-class dual-view `W_c` & thresholds | `tau_dissonance`, `tau_param`, `tau_conflict`, `n_conflict_classes` |
| `artifacts/benchmarks/summary.json` | Aggregate metrics, config & 95% bootstrap CIs | `overall_hwsa`, `overall_frr_qc`, `peak_vram_gb` |
| `artifacts/benchmarks/predictions.jsonl` | Full per-query log (`4,375` rows) | Full text predictions + gate internals |
| `artifacts/benchmarks/plot_data/summary_metrics.csv` | Grouped bar charts (`HwSA`, `FRR`, `Echo%`, `Abstain%`, `Latency`) | `dataset, regime, hwsa, hwsa_ci95_low, hwsa_ci95_high, frr, distractor_echo_rate, abstain_rate, grounded_rate, steer_rate, early_exit_rate, mean_flops_saved_pct, mean_latency_ms` |
| `artifacts/benchmarks/plot_data/routing_matrix.csv` | Stacked bar charts of Tri-State Gate decisions | `dataset, regime, action, count, fraction, mean_d_e, mean_p_param, mean_p_conflict, mean_alpha` |
| `artifacts/benchmarks/plot_data/per_query_metrics.csv` | Scatter plots ($D_E$ vs $P_{\text{param}}$), ROC/AURC, latency boxplots | `dataset, regime, qid, action, hwsa, d_e, p_param, p_conflict, alpha, steering_scale, decode_tokens, latency_ms` |
| `artifacts/benchmarks/plot_data/steering_sweep.csv` | Sensitivity line chart (`FRR` & `Echo%` vs `steering_scale`) | `steering_scale, dataset, regime, hwsa, frr, distractor_echo_rate, abstain_rate` |

### Example Presentation Chart Script (run in any Python env with `pandas` & `matplotlib`)
```python
import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("artifacts/benchmarks/plot_data/summary_metrics.csv")
df = df[df["dataset"] != "ALL"]

# 1. Grouped Bar Chart: HwSA across Datasets & Regimes
piv = df.pivot(index="dataset", columns="regime", values="hwsa")
ax = piv.plot(kind="bar", rot=0, figsize=(8, 4.5), title="STEER-RAG HwSA Across Regimes")
ax.set_ylabel("HwSA Score")
ax.set_ylim(0, 1.0)
plt.tight_layout()
plt.savefig("artifacts/benchmarks/plot_data/hwsa_by_regime.png", dpi=200)

# 2. Stacked Tri-State Routing Distribution
rt = pd.read_csv("artifacts/benchmarks/plot_data/routing_matrix.csv")
rt["cell"] = rt["dataset"] + "/" + rt["regime"]
rt_piv = rt.pivot(index="cell", columns="action", values="fraction")[["GROUNDED", "STEER", "EARLY_EXIT"]]
rt_piv.plot(kind="bar", stacked=True, figsize=(10, 4.5), title="Tri-State Routing Distribution")
plt.ylabel("Fraction of Queries")
plt.tight_layout()
plt.savefig("artifacts/benchmarks/plot_data/routing_distribution.png", dpi=200)
```

---

## 6. Verify Zero C-Drive Footprint

After running benchmarks on your GPU laptop, confirm no caches leaked onto `C:`:

```powershell
@("$env:USERPROFILE\.cache\huggingface", "$env:USERPROFILE\.cache\torch", "$env:LOCALAPPDATA\pip\cache") | ForEach-Object { if (Test-Path $_) { "CHECK: $_" } else { "CLEAN: $_" } }
```
