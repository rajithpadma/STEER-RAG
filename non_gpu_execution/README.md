# STEER-RAG (SurgiKV) — Non-GPU / CPU Execution Project

Self-contained CPU implementation of STEER-RAG tailored for laptops without a dedicated NVIDIA CUDA GPU (verified on `Intel Core Ultra 5 225H`, `16.66 GB` RAM, `Intel(R) Graphics`, Zero C-Drive footprint).

## Hardware Adaptation vs. GPU Edition
- **Backbone:** `Qwen/Qwen2.5-0.5B-Instruct` (`bfloat16` on CPU, `24` layers, `hidden_size=896`, `14` query heads / `2` GQA KV heads, `head_dim=64`) keeping process RSS memory `< 3.0 GB`.
- **Hook Layers:** `L/3 = 8` (`h_q`) and `L/2 = 12` (`h_ctx`, surgical `DynamicCache` key patching).
- **Zero C-Drive Isolation:** Shares `..\.cache` and `..\venv` on the USB drive, reads `..\data_corpus` and `..\SABER-GRAB` read-only, and writes all CPU artifacts strictly inside `non_gpu_execution\artifacts\`.

## Quick Start (PowerShell from `F:\STEER-RAG`)

```powershell
$PROJECT_ROOT = (Get-Location).Path
$env:HF_HOME = "$PROJECT_ROOT\.cache\huggingface"
$env:HF_HUB_CACHE = "$PROJECT_ROOT\.cache\huggingface\hub"
$env:TRANSFORMERS_CACHE = "$PROJECT_ROOT\.cache\huggingface\hub"
$env:TORCH_HOME = "$PROJECT_ROOT\.cache\torch"
$env:PIP_CACHE_DIR = "$PROJECT_ROOT\.cache\pip"
$env:TEMP = "$PROJECT_ROOT\.cache\tmp"
$env:TMP = "$PROJECT_ROOT\.cache\tmp"
$env:HF_HUB_DISABLE_XET = "1"
$env:HF_HUB_DISABLE_SYMLINKS_WARNING = "1"
```

### 1. Run Phase-by-Phase CPU Verification Gates
```powershell
.\venv\Scripts\python.exe -m pytest non_gpu_execution/tests/test_hooks.py non_gpu_execution/tests/test_vector.py non_gpu_execution/tests/test_kv_patcher.py non_gpu_execution/tests/test_engine.py -v -s
```

### 2. Run Calibration & Benchmark Evaluation
Quick run (10 records × 3 datasets × 3 regimes):
```powershell
.\venv\Scripts\python.exe non_gpu_execution\run_pipeline.py --local-files-only --n-probe-samples 40 --max-samples 10
```

Larger run (e.g., 50 records per dataset):
```powershell
.\venv\Scripts\python.exe non_gpu_execution\run_pipeline.py --local-files-only --n-probe-samples 100 --max-samples 50
```

### Outputs
- `non_gpu_execution/artifacts/v_steer_qwen05b.pt` — 200-pair SVD steering vector (`5,217 B < 15 KB`)
- `non_gpu_execution/artifacts/conflict_gate_qwen05b.pt` — Calibrated `W_p`, `b_p`, and `tau_dissonance`
- `non_gpu_execution/artifacts/benchmarks/predictions.jsonl` — Per-query predictions & gate metrics
- `non_gpu_execution/artifacts/benchmarks/summary.json` — HwSA, FRR, abstention, FLOP savings, latency, and peak RSS RAM
