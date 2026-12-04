# STEER-RAG (SurgiKV) — Strict Pendrive Execution Guide (`instruction_new.md`)

This guide executes **100% from your USB pendrive** using the **already-installed Python 3.12 interpreter (`python312\python.exe`)** and **already-installed packages (`venv\Lib\site-packages`)**—with **zero extra installs**, **drive-letter independence** (`D:\`, `E:\`, `F:\`, etc.), and **zero bytes written to `C:`**.

---

## Pre-Check Before Starting

* **Free space on USB pendrive:** Keep **`~9–10 GB` free** on the pendrive before running Step 4A (one-time download of `Qwen/Qwen3-4B-Instruct-2507` weights into `.cache\huggingface\hub\`).
* **No `pip install` needed:** All dependencies (`torch+cu128`, `transformers`, `bitsandbytes`, `accelerate`, `datasets`, `scikit-learn`, `tqdm`, `pytest`) are already installed in `venv\Lib\site-packages` on the pendrive.
* **Why we call `python312\python.exe` instead of `venv\Scripts\python.exe`:** `venv\pyvenv.cfg` hardcodes the drive letter from original setup (`E:\`), so calling `python312\python.exe` directly with `PYTHONPATH` pointing to `venv\Lib\site-packages` works reliably on **any** drive letter without editing or reinstalling anything.

---

## Step 1 — Open PowerShell in the Pendrive Folder & Map All Directories

Open Windows PowerShell, `cd` into your pendrive's `STEER-RAG` folder (example: `cd F:\STEER-RAG`), and run this block **once per PowerShell session**:

```powershell
# 1. Anchor strictly to the current pendrive project directory
$PROJECT_ROOT = (Get-Location).Path
$PY = "$PROJECT_ROOT\python312\python.exe"

# 2. Check pendrive free space (~9-10 GB recommended for Qwen3-4B download) & GPU status
$driveLetter = (Get-Item $PROJECT_ROOT).PSDrive.Name
Get-PSDrive $driveLetter | Select-Object Name, @{N="FreeGB";E={[math]::Round($_.Free/1GB, 2)}}
nvidia-smi

# 3. Redirect ALL Hugging Face, PyTorch, Triton, Pip & Temp directories strictly onto the pendrive
$CacheDirs = @(
    "$PROJECT_ROOT\.cache\huggingface",
    "$PROJECT_ROOT\.cache\huggingface\hub",
    "$PROJECT_ROOT\.cache\huggingface\datasets",
    "$PROJECT_ROOT\.cache\torch",
    "$PROJECT_ROOT\.cache\triton",
    "$PROJECT_ROOT\.cache\pip",
    "$PROJECT_ROOT\.cache\tmp"
)
foreach ($dir in $CacheDirs) { New-Item -ItemType Directory -Force -Path $dir | Out-Null }

$env:HF_HOME = "$PROJECT_ROOT\.cache\huggingface"
$env:HF_HUB_CACHE = "$PROJECT_ROOT\.cache\huggingface\hub"
$env:TRANSFORMERS_CACHE = "$PROJECT_ROOT\.cache\huggingface\hub"
$env:HF_DATASETS_CACHE = "$PROJECT_ROOT\.cache\huggingface\datasets"
$env:TORCH_HOME = "$PROJECT_ROOT\.cache\torch"
$env:TRITON_CACHE_DIR = "$PROJECT_ROOT\.cache\triton"
$env:PIP_CACHE_DIR = "$PROJECT_ROOT\.cache\pip"
$env:TEMP = "$PROJECT_ROOT\.cache\tmp"
$env:TMP = "$PROJECT_ROOT\.cache\tmp"
$env:HF_HUB_DISABLE_SYMLINKS_WARNING = "1"

# 4. Lock Python imports strictly to pendrive Python + pendrive site-packages (block C:\ user-site)
$env:PYTHONNOUSERSITE = "1"
$env:PYTHONPATH = "$PROJECT_ROOT\venv\Lib\site-packages;$PROJECT_ROOT"
$env:PATH = "$PROJECT_ROOT\python312;$PROJECT_ROOT\python312\Scripts;$PROJECT_ROOT\venv\Scripts;$env:PATH"

# Override 'python' in this shell session so C:\ system Python is never invoked accidentally
function global:python { & "$PROJECT_ROOT\python312\python.exe" @args }
```

---

## Step 2 — Verify Pendrive Mapping, GPU CUDA & Installed Modules (Zero C-Drive Check)

Run this check before executing the pipeline. It confirms every module loads from the pendrive and **zero paths come from `C:`**:

```powershell
python -c "import sys, torch, transformers, bitsandbytes, datasets, sklearn, tqdm, pytest; from src.env_setup import assert_zero_c_drive_env; assert_zero_c_drive_env(); print('exe:', sys.executable); print('C-drive sys.path entries:', [p for p in sys.path if p.upper().startswith('C:')]); print('torch:', torch.__version__, '| transformers:', transformers.__version__, '| cuda:', torch.cuda.is_available(), '| gpu:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU-ONLY')"
```

**Expected checks:**
* `exe:` points to `<USB>:\STEER-RAG\python312\python.exe`
* `C-drive sys.path entries:` is `[]` (empty)
* `cuda:` is `True` with your NVIDIA RTX GPU name printed

---

## Step 3 — Run Backward-Verification Tests (Optional Sanity Gate)

Verifies hooks, `Qwen3-4B` projection shapes, leak-free calibration loader, 3-class dual-view gate, Inverse-CAD decode, and CSV exporters while keeping pytest temps on the pendrive:

```powershell
python -m pytest tests/test_hooks.py tests/test_vector.py tests/test_kv_patcher.py tests/test_engine.py tests/test_pipeline_eval.py -v -rs --basetemp="$PROJECT_ROOT\.cache\tmp\pytest_run"
```

---

## Step 4 — Execute Run 3 (`Qwen/Qwen3-4B-Instruct-2507`, Peak VRAM ~`3.5–4.2 GB`)

### 4A. First-Time Setup: Download Model Weights + Calibrate Artifacts + Steering Sweep
*(Requires internet once and `~9–10 GB` free space on your pendrive to cache `Qwen/Qwen3-4B-Instruct-2507` into `.cache\huggingface\hub\`. Rebuilds `artifacts\v_steer_qwen3_4b.pt` and `artifacts\conflict_gate_qwen3_4b.pt`, sweeps `lambda in {1.5, 3.0, 4.5, 6.0}` on 50 samples per dataset/regime, and exports `artifacts\benchmarks\plot_data\steering_sweep.csv`.)*

```powershell
python run_pipeline.py --rebuild-artifacts --max-samples 50 --sweep-scales 1.5 3.0 4.5 6.0 --sweep-only
```

### 4B. Full Offline Run 3 Benchmark (`4,375` Queries)
Once Step 4A finishes, `Qwen3-4B-Instruct-2507` and its calibrated artifacts are stored on the pendrive. Run the full evaluation **100% offline** (replace `4.5` if Step 4A selected a different best `lambda`):

```powershell
python run_pipeline.py --local-files-only --steering-scale 4.5
```

### 4C. Optional Zero-Download A/B Run on Already-Cached `Qwen/Qwen2.5-3B-Instruct`
If you want to benchmark the new Run 3 gate/calibration logic on your already-cached `Qwen2.5-3B-Instruct` **before** downloading `Qwen3-4B-Instruct-2507` (`0` downloads):

```powershell
python run_pipeline.py --model-name Qwen/Qwen2.5-3B-Instruct --local-files-only --rebuild-artifacts --steering-scale 4.5
```

### 4D. Re-Export Plot CSVs Only (No GPU Required)
Regenerates `artifacts\benchmarks\plot_data\*.csv` from existing `predictions.jsonl` & `summary.json`:

```powershell
python run_pipeline.py --export-only
```

---

## Step 5 — Confirm Zero C-Drive Footprint After Running

Verify nothing was written into default `C:` caches:

```powershell
@("$env:USERPROFILE\.cache\huggingface", "$env:USERPROFILE\.cache\torch", "$env:USERPROFILE\.cache\triton", "$env:LOCALAPPDATA\pip\cache") | ForEach-Object { if (Test-Path $_) { "WARNING (exists on C:): $_" } else { "CLEAN: $_" } }
```

All outputs and plot-ready CSVs are saved strictly inside your pendrive under:
* `artifacts\v_steer_qwen3_4b.pt` & `artifacts\conflict_gate_qwen3_4b.pt`
* `artifacts\benchmarks\summary.json` & `artifacts\benchmarks\predictions.jsonl`
* `artifacts\benchmarks\plot_data\summary_metrics.csv`, `routing_matrix.csv`, `per_query_metrics.csv`, `steering_sweep.csv`






python run_pipeline.py --local-files-only --rebuild-artifacts --n-probe-samples 400 --sweep-tau 0.30 0.40 0.50 0.60 --max-samples 50 --sweep-only
python run_pipeline.py --local-files-only

python run_pipeline.py --model-name Qwen/Qwen3-14B-Instruct --quant-mode bf16 --device-map auto --enable-nli --enable-dual-path --fit-dual-beliefs --enable-corroboration --rebuild-artifacts --n-probe-samples 400 --target-risk 0.15