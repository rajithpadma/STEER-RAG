# STEER-RAG: Frozen-LLM Tri-State Routing, Latent Calibration & Dual-Belief Evidence Arbitration

**STEER-RAG** is a training-free runtime control framework for **small frozen language models (0.5B–4B)** in retrieval-augmented generation (RAG). Without updating a single LLM weight, it resolves three simultaneous failure modes across clean evidence (**Q100**), entity-level conflicting misinformation (**QC**), and topically similar unanswerable distractors (**Q0**) inside consumer 4-bit VRAM (**2.47–5.06 GB**) or CPU-only memory (**1.94 GB RSS**).

![STEER-RAG Architecture](papers/figures/p1_arch.png)

---

## Key Capabilities

1. **Frozen-LLM Tri-State Routing (`src/engine/conflict_detector.py`, `src/pipeline/steer_engine.py`)**  
   Dispatches every query in one $O(S)$ prefill pass into:
   - **`GROUNDED`**: Contextual answering reusing the prefill `DynamicCache` with a concise `[ABSTAIN]`-aware prompt.
   - **`STEER`**: Memory override (`decouple_pk_steer=True`, achieving **0.00% echo** across all 213 routed queries in Run 4B) plus modular passage-scoped KV steering (`SurgicalKVPatcher` injecting an `11.88 KB` rank-1 SVD vector `v_steer` on Qwen3-4B Layer 18 `k_proj`) and optional **Inverse-CAD** contrastive decoding.
   - **`EARLY_EXIT`**: Token-zero `[ABSTAIN]` termination (`0` decode tokens), skipping `model.generate()` completely.

2. **Attention-Normalized Latent Probing & Overfit-Proof Calibration (`src/models/hooks.py`)**  
   - Extracts exact **Qwen3** per-head `RMSNorm` (`q_norm`, `k_norm`), **RoPE**, and GQA `repeat_kv` attention attribution ($\alpha$), cosine Latent Dissonance ($D_E$), orthogonal residual projections, and 4 next-token divergence metrics (`cb_ent`, `rag_ent`, `logit_js`, `top1_agree`).
   - Resolves high-dimensional probing overfits (`||w_p|| = 18.10 -> 6.04–6.40`) via **PCA-32** compression, variance flooring ($\sigma \ge 0.20$), leak-free **GroupKFold** excluding eval questions, balanced class weighting, **Platt temperature scaling** ($T \in [0.62, 0.77]$), and decoupled regime cutoffs ($\tau_{\mathrm{unans}}$ vs. $\tau_{\mathrm{qc}}$).

3. **Track B Dual-Belief Evidence Arbitration (`src/engine/verifier.py`)**  
   - Pairs frozen internal states with `cross-encoder/nli-deberta-v3-large` (`NLIVerifier`), `SemanticClusterer`, and `MultiSourceCorroborator` (TF-IDF).
   - Evaluates parametric reliability ($p_{\mathrm{pk}}$) and contextual sufficiency ($p_{\mathrm{ck}}$) independently via symmetric **DualBeliefMLP** (`7,685-D -> 512 -> 128 -> 1`) calibrated with split-conformal risk control ($\tau_{\mathrm{pk}} = \tau_{\mathrm{ck}} = 0.19$, $\hat{R} \le 0.15$) into four epistemic quadrants (`C00`, `C01`, `C10`, `C11`).

4. **Consumer GPU & Non-GPU Portability (`src/env_setup.py`, `non_gpu_execution/`)**  
   - Supports 4-bit NF4, 8-bit, and `bf16` loading (`src/models/loader.py`), plus a standalone CPU-only `Qwen2.5-0.5B-Instruct` pipeline.
   - Enforces **Zero C-Drive Leakage**: pins `HF_HOME`, Torch caches, and artifacts strictly inside the workspace `.cache/` directory.

---

## Verified Benchmark Results (`n = 4,375`)

Evaluated across **ConflictBank** (`1,499`), **HotpotQA** (`1,467`), and **Natural Questions** (`1,409`):

| Configuration | $n$ | HwSA ↑ | Q0 Abstention ↑ | QC Echo ↓ | Mean Tokens ↓ | FLOPs Saved ↑ | Latency (ms) | Memory |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **Run 1** (`Qwen2.5-3B` Uncal.) | 4,375 | 31.13% | 10.53% | 48.44% | 8.17 | 74.46% | 935.5 | 2.47 GB VRAM |
| **Run 2** (`Qwen2.5-3B` Tuned)* | 4,375 | 60.62% | 80.80% | 39.71% | 4.47 | 86.04% | 482.8 | 2.47 GB VRAM |
| **Run 3** (`Qwen3-4B` Raw 2560-D) | 4,375 | 48.09% | 36.53% | 36.36% | 15.62 | 51.18% | 1,572.0 | 3.53 GB VRAM |
| **Run 4A** (`Qwen3-4B` Track A) | 434 | **70.05%** | **98.67%** | 35.07% | — | — | **976.2** | 3.53 GB VRAM |
| **Run 4B** (`Qwen3-4B` Track B + NLI) | 4,375 | **69.92%** | 91.73% | **22.04%** | **3.17** | **90.10%** | 6,010.0 | 5.06 GB VRAM |
| **CPU 0.5B** (`Qwen2.5-0.5B` CPU) | 86 | 45.35% | 63.33% | 19.23% | 3.12 | — | 5,627.5 | 1.94 GB RSS |

*\*Run 2 aggregates from `summary_2.json` (`n=4,375`); partial `predictions_2.jsonl` on disk retains `3,421` rows.*

* **SABER Selective Alignment (Run 4B):** Turns Selective Score positive (**+2.42%** overall / **+5.70%** on `Q100+QC`), lowers Risk $R_C$ to **46.88%**, and achieves **79.77% Abstention $F_1$**.
* **Zero-Token Compute Savings (Run 4B):** **66.06%** of all queries finish in `0` decode tokens (`2,677` `EARLY_EXIT` + `213` zero-decode `STEER` reuses).

---

## Repository Structure

```text
STEER-RAG/
├── run_pipeline.py                 # Main GPU calibration, sweep & evaluation CLI
├── src/
│   ├── env_setup.py                # Zero-C-Drive workspace cache pinning
│   ├── models/                     # Model loader (NF4/8bit/bf16) & Qwen3 RoPE/qk_norm hooks
│   ├── engine/                     # SVD vector builder, SurgicalKVPatcher, ConflictDetector, NLI Verifier
│   ├── pipeline/                   # Tri-state routing & generation engine (steer_engine.py)
│   └── evaluation/                 # Regimes (Q100/QC/Q0), HwSA/FRR/SABER/GRAB metrics & CSV exporters
├── tests/                          # Unit tests (26 passed, 1 CUDA-gated skip on CPU)
├── non_gpu_execution/              # Standalone CPU-only Qwen2.5-0.5B-Instruct pipeline & tests
├── artifacts/                      # Saved gates (conflict_gate_*.pt), v_steer vectors & Run 4B logs
├── data_corpus/                    # Prepared calibration & evaluation index files
├── papers/                         # Three IEEE conference papers (.tex & .docx) + vector/PNG figures
├── IEEE PAPERS/                    # Paper ideation notes & IEEE format templates
├── summary_{1,2,3}.json            # Historical benchmark summaries (Runs 1–3)
└── predictions_{1,2,3}.jsonl       # Historical per-query JSONL logs (Runs 1–3)
```

---

## Setup & Installation

### Prerequisites
- Python **3.10–3.12**
- PyTorch with CUDA (for GPU 4-bit NF4 Track A/B) or CPU-only PyTorch (for `non_gpu_execution/`)
- Core packages: `torch`, `transformers`, `accelerate`, `bitsandbytes`, `scikit-learn`, `numpy`, `scipy`, `pytest`, `tqdm`

### 1. Clone and Create Virtual Environment
```bash
git clone https://github.com/rajithpadma/STEER-RAG.git
cd STEER-RAG
python -m venv venv
```

Activate on Windows (`cmd` / PowerShell):
```powershell
.\venv\Scripts\activate
pip install torch transformers accelerate bitsandbytes scikit-learn numpy scipy tqdm pytest
```

### 2. Local Cache Isolation (Recommended on Windows)
`src/env_setup.py` automatically pins caches inside `.cache/` relative to the project root, or you can set them explicitly in PowerShell before running:
```powershell
$ROOT = (Get-Location).Path
$env:HF_HOME = "$ROOT\.cache\huggingface"
$env:TORCH_HOME = "$ROOT\.cache\torch"
```

---

## Running Verification & Benchmarks

### 1. Run Unit Tests
```powershell
.\venv\Scripts\python.exe -m pytest tests -v
```
*(Expected on non-CUDA / standard environment: `26 passed, 1 skipped` in `tests/test_hooks.py`.)*

### 2. Run Track A (Fast Calibrated Latent Gate, ~3.5 GB VRAM)
```powershell
.\venv\Scripts\python.exe run_pipeline.py --quant-mode 4bit --pca-dim 32
```

### 3. Run Track B (Full Dual-Belief NLI + Conformal Risk Control, ~5.1 GB VRAM)
```powershell
.\venv\Scripts\python.exe run_pipeline.py `
  --quant-mode 4bit `
  --enable-nli `
  --fit-dual-beliefs `
  --enable-corroboration `
  --target-risk 0.15
```

### 4. Quick Offline / Subset Smoke Run (Using Cached Weights & Artifacts)
```powershell
.\venv\Scripts\python.exe run_pipeline.py --local-files-only --max-samples 20
```

### 5. CPU-Only Execution (`Qwen2.5-0.5B-Instruct`, < 2 GB RAM)
```powershell
.\venv\Scripts\python.exe non_gpu_execution\run_pipeline.py --local-files-only --n-probe-samples 40 --max-samples 10
```

---

## Research Papers (`papers/`)

Three standalone IEEE conference manuscripts generated from workspace logs and checkpoints are included in `papers/`:
1. **Paper 1 (`papers/paper_1.tex`, `papers/paper_1.docx`)**: *STEER-RAG: Frozen-LLM Tri-State Routing, Token-Zero Abstention, and Passage-Scoped KV Steering for Edge Retrieval-Augmented Generation*
2. **Paper 2 (`papers/paper_2.tex`, `papers/paper_2.docx`)**: *Diagnosing the Fluent Dissonance Paradox: Attention-Normalized Latent Probing and Overfit-Proof Gate Calibration in Frozen LLMs*
3. **Paper 3 (`papers/paper_3.tex`, `papers/paper_3.docx`)**: *Dual-Belief Evidence Arbitration: Decoupling Parametric Confidence and Contextual Sufficiency via NLI Cross-Checking and Conformal Calibration*

---

## Authors & Contact
- **P. Rajith** — `rajith.work365@gmail.com`
- **Dr. Rajiv Iyer** — `rajivkjs@gmail.com`
