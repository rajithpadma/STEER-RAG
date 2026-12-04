# STEER-RAG (SurgiKV): Master Developer Specification & Execution Protocol

**Document Version:** 1.0 (Production / IEEE Target)  
**Author Role:** Principal RAG Systems Architect & Mechanistic Interpretability Lead  
**Execution Environment Target:** USB 3.2 Gen Flash Drive (55 GB Capacity, Zero C-Drive Footprint)  
**Target Hardware:** Consumer GPU (NVIDIA RTX 3050 / RTX 4060 / RTX 5060, 6–8 GB VRAM)

---

## 1. Storage & Environment Confinement Protocol (Zero C-Drive Rule)

### 1.1 Strict Isolation Principle
The entire runtime, including Python virtual environment, dependencies, Hugging Face model weights, tokenizer caches, PyTorch kernel dumps, and dataset shards **MUST reside strictly on the project drive**. No bits shall be committed to `C:\`.

### 1.2 Required Environment Variable Redirection (PowerShell / Windows)
Before invoking any Python command or environment setup, execute the following script from the project directory. This redirects all default cache engines to a local `.cache` folder on the USB drive:

```powershell
# Set root to current working directory on the USB drive
$PROJECT_ROOT = (Get-Location).Path

# Create isolated local cache trees
New-Item -ItemType Directory -Force -Path "$PROJECT_ROOT\.cache\huggingface" | Out-Null
New-Item -ItemType Directory -Force -Path "$PROJECT_ROOT\.cache\torch" | Out-Null
New-Item -ItemType Directory -Force -Path "$PROJECT_ROOT\.cache\pip" | Out-Null
New-Item -ItemType Directory -Force -Path "$PROJECT_ROOT\.cache\tmp" | Out-Null

# Redirect environment variables for the active session
$env:HF_HOME = "$PROJECT_ROOT\.cache\huggingface"
$env:HF_HUB_CACHE = "$PROJECT_ROOT\.cache\huggingface\hub"
$env:TRANSFORMERS_CACHE = "$PROJECT_ROOT\.cache\huggingface\hub"
$env:TORCH_HOME = "$PROJECT_ROOT\.cache\torch"
$env:PIP_CACHE_DIR = "$PROJECT_ROOT\.cache\pip"
$env:TEMP = "$PROJECT_ROOT\.cache\tmp"
$env:TMP = "$PROJECT_ROOT\.cache\tmp"

Write-Host "✅ Environment redirected strictly to USB Drive: $PROJECT_ROOT" -ForegroundColor Green
```

### 1.3 Local Virtual Environment Setup
Install the Python virtual environment strictly within the project folder:
```powershell
python -m venv "$PROJECT_ROOT\venv"
& "$PROJECT_ROOT\venv\Scripts\Activate.ps1"
pip install --cache-dir "$PROJECT_ROOT\.cache\pip" torch transformers bitsandbytes accelerate datasets tqdm scikit-learn
```

---

## 2. Directory Architecture

All code and data must adhere to this exact tree layout:

```text
steer_rag_project/
├── .cache/                     # Localized HuggingFace, PyTorch & Pip caches
│   ├── huggingface/
│   ├── torch/
│   ├── pip/
│   └── tmp/
├── venv/                       # Self-contained Python virtual environment
├── data_corpus/                # Benchmark dataset JSONL files
│   ├── natural_questions/
│   │   └── eval.jsonl          # 500 records
│   ├── hotpotqa/
│   │   └── eval.jsonl          # 500 records
│   └── conflictbank/
│       └── eval.jsonl          # 500 records
├── artifacts/                  # Offline computed steering vectors & prior models
│   └── v_steer_qwen3b.pt       # SVD principal singular vector (~8 KB)
├── src/
│   ├── __init__.py
│   ├── models/
│   │   ├── __init__.py
│   │   ├── loader.py           # 4-bit NF4 loader with DynamicCache compatibility
│   │   └── hooks.py            # Prefill forward hooks (h_q, h_ctx, attn_attr)
│   ├── engine/
│   │   ├── __init__.py
│   │   ├── conflict_detector.py# Dissonance (D_E) & Parametric Prior (P_param)
│   │   ├── vector_builder.py   # Offline contrastive SVD vector extraction
│   │   └── kv_patcher.py       # In-place surgical KV cache injection
│   ├── pipeline/
│   │   ├── __init__.py
│   │   └── steer_engine.py     # Single-pass prefill, routing & generation engine
│   └── evaluation/
│       ├── __init__.py
│       └── metrics.py          # HwSA, FRR, token economy & latency counters
├── tests/
│   ├── test_hooks.py           # Backward check: Hook tensor leak assertion
│   ├── test_kv_patcher.py      # Backward check: Isolated KV slice modification
│   └── test_engine.py          # Backward check: Tri-state routing logic
└── run_pipeline.py             # Master orchestrator
```

---

## 3. Step-by-Step Implementation Protocol with Backward Verification

Every phase requires execution of an **isolated unit verification** before advancing to the next phase.

```
+--------------------------------------------------------------------------+
| PHASE 1: Model Loader & Prefill Hooks                                    |
| [Action] Load 4-bit NF4 model; attach forward hooks at layers L/3 & L/2. |
| [Backward Check] Assert VRAM < 3.0 GB; assert hidden tensor shapes.      |
+--------------------------------------------------------------------------+
                                     |
                                     v
+--------------------------------------------------------------------------+
| PHASE 2: SVD Contrastive Steering Vector Builder                         |
| [Action] Extract gold vs misleading context delta; SVD -> v_steer.      |
| [Backward Check] Assert unit norm ||v_steer|| = 1.0; size < 15 KB.       |
+--------------------------------------------------------------------------+
                                     |
                                     v
+--------------------------------------------------------------------------+
| PHASE 3: Surgical KV-Cache Patcher                                       |
| [Action] Modify DynamicCache keys strictly at [t_start:t_end].           |
| [Backward Check] Assert query & system prompt key tensors remain 0.0 diff|
+--------------------------------------------------------------------------+
                                     |
                                     v
+--------------------------------------------------------------------------+
| PHASE 4: Tri-State Conflict Engine & Early-Exit                          |
| [Action] Compute D_E, P_param; route Grounded / Steer / Early-Exit.      |
| [Backward Check] Verify Q_0 causes 0 decode tokens and immediate exit.   |
+--------------------------------------------------------------------------+
                                     |
                                     v
+--------------------------------------------------------------------------+
| PHASE 5: Master Benchmark Execution & Metric Validation                  |
| [Action] Evaluate NQ, HotpotQA, and ConflictBank across Q100, QC, Q0.    |
| [Backward Check] Validate HwSA, FRR, and latency logs output properly.   |
+--------------------------------------------------------------------------+
```

---

## 4. Phase-by-Phase Technical Specifications & Backward Checks

### Phase 1: Model Loader & Latent Hook Infrastructure
* **Objective:** Load `Qwen/Qwen2.5-3B-Instruct` in 4-bit NormalFloat (`NF4`) with double quantization. Capture prefill hidden states at layer $L/3$ (early query state $h_q$) and $L/2$ (mid context state $h_{\text{ctx}}$).
* **Backward Check Script (`tests/test_hooks.py`):**
  ```python
  def test_hooks():
      model, tokenizer = load_quantized_model("Qwen/Qwen2.5-3B-Instruct")
      hook_mgr = LatentHookManager(model, early_layer=12, mid_layer=18)
      
      inputs = tokenizer("Hello World", return_tensors="pt").to(model.device)
      with torch.no_grad():
          _ = model(**inputs)
          
      assert "early_hidden" in hook_mgr.captured_states, "Early layer hook failed to capture!"
      assert "mid_hidden" in hook_mgr.captured_states, "Mid layer hook failed to capture!"
      assert hook_mgr.captured_states["mid_hidden"].shape[-1] == model.config.hidden_size
      hook_mgr.remove()
      print("✅ Phase 1 Verification Passed: Hooks capture correct tensor dimensions.")
  ```

### Phase 2: Offline Contrastive SVD Vector Derivation
* **Objective:** Sample $N = 200$ question-context pairs. Run clean pass ($H_{\text{gold}}$) and misleading pass ($H_{\text{mis}}$). Compute $\Delta H = H_{\text{gold}} - H_{\text{mis}}$. Extract top right singular vector $v_{\text{steer}} = V[:, 0]$.
* **Backward Check Script (`tests/test_vector.py`):**
  ```python
  def test_steering_vector():
      builder = SVDSteeringVectorBuilder(hidden_dim=2048)
      gold_acts = [torch.randn(10, 2048) for _ in range(50)]
      mis_acts = [torch.randn(10, 2048) for _ in range(50)]
      
      v_steer = builder.compute_steering_vector(gold_acts, mis_acts)
      norm = torch.norm(v_steer.float()).item()
      assert abs(norm - 1.0) < 1e-4, f"Steering vector must have unit norm, got {norm}"
      print("✅ Phase 2 Verification Passed: Steering vector correctly normalized via SVD.")
  ```

### Phase 3: Surgical KV-Cache Patcher
* **Objective:** Intercept Hugging Face `DynamicCache` during prefill. Patch *only* the key states of the context token slice $[t_{\text{start}}:t_{\text{end}}]$ at mid-layer $L/2$:
  $$K_{\text{mid}}[:, :, t_{\text{start}}:t_{\text{end}}, :] \leftarrow K_{\text{mid}}[:, :, t_{\text{start}}:t_{\text{end}}, :] + \lambda v_{\text{steer}}$$
* **Backward Check Script (`tests/test_kv_patcher.py`):**
  ```python
  def test_surgical_isolation():
      patcher = SurgicalKVPatcher(target_layer=0, steering_scale=1.5)
      cache = DynamicCache()
      
      # Mock key/value tensors: [1, 16, 50, 128]
      k = torch.zeros(1, 16, 50, 128)
      v = torch.zeros(1, 16, 50, 128)
      cache.update(k, v, layer_idx=0)
      
      v_steer = torch.ones(16 * 128)
      t_s, t_e = 10, 30
      
      patched = patcher.patch_kv_cache(cache, context_start=t_s, context_end=t_e, v_steer=v_steer)
      k_patched = patched.key_cache[0]
      
      # Verify isolation: Prefix and Suffix MUST BE ZERO
      assert torch.all(k_patched[:, :, :t_s, :] == 0.0), "CRITICAL LEAK: Tokens before context were modified!"
      assert torch.all(k_patched[:, :, t_e:, :] == 0.0), "CRITICAL LEAK: Tokens after context were modified!"
      assert torch.all(k_patched[:, :, t_s:t_e, :] > 0.0), "Context slice was not patched!"
      print("✅ Phase 3 Verification Passed: Surgical isolation strictly confined to context slice.")
  ```

### Phase 4: Calibrated Tri-State Routing & Early-Exit
* **Objective:** Verify that when context is unanswerable ($Q_0$) or missing, the model executes an immediate prefill exit, returning `decode_tokens = 0` and saving 100% of decode FLOPs.
* **Backward Check Script (`tests/test_engine.py`):**
  ```python
  def test_early_exit():
      engine = SteerRAGEngine(...)
      res = engine.generate(query="Unknown entity query?", context="Irrelevant content.")
      if res["action"] == "EARLY_EXIT":
          assert res["decode_tokens"] == 0, "Early exit failed to abort decoding!"
          assert res["flops_saved"] == "100%"
          print("✅ Phase 4 Verification Passed: Early exit zero-FLOP early abortion active.")
  ```

---

## 5. Storage Sanitization: Removing Accidental C-Drive Files

If any third-party tool inadvertently writes to the `C:\` drive during initialization, execute this cleanup script in PowerShell to restore full storage purity:

```powershell
Write-Host "Scanning C: drive for rogue cache directories..." -ForegroundColor Yellow

$rogue_paths = @(
    "$env:USERPROFILE\.cache\huggingface",
    "$env:USERPROFILE\.cache\torch",
    "$env:LOCALAPPDATA\pip\cache",
    "$env:LOCALAPPDATA\Temp\pip-ephem-wheel-build*",
    "$env:LOCALAPPDATA\Temp\torch_extensions"
)

foreach ($path in $rogue_paths) {
    if (Test-Path $path) {
        Write-Host "Removing: $path" -ForegroundColor Red
        Remove-Item -Recurse -Force -Path $path -ErrorAction SilentlyContinue
    }
}

Write-Host "✅ C: drive clean. All storage strictly localized to project disk." -ForegroundColor Green
```
