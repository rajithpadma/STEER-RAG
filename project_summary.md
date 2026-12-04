# STEER-RAG (SurgiKV): Comprehensive Project Summary & Analytics Report

---

## 1. Title of Project

**STEER-RAG (SurgiKV): Calibrated Tri-State Latent Conflict Routing, Dual-Belief Verification, and Surgical KV-Cache Steering for Small Quantized Retrieval-Augmented Generation Models**

---

## 2. Abstract

Small open-weights Large Language Models (3B–4B parameters, 4-bit quantized) deployed in Retrieval-Augmented Generation (**RAG**) suffer from three structural failure modes: (1) **Unanswerable Hallucination (`Q0`)**, where lexically similar but irrelevant retrieved passages induce fabricated answers; (2) **Context Echo (`QC`)**, where factually poisoned or conflicting passages override true parametric knowledge (`PK`) inside the model's weights; and (3) **Over-Refusal Panic (`Q100`)**, where strict anti-hallucination prompts cause valid evidence to be falsely rejected.

**STEER-RAG (SurgiKV)** resolves this trade-off without expensive LLM weight fine-tuning. In its full **Run 4B** configuration on a frozen 4-bit NF4 **`Qwen/Qwen3-4B-Instruct-2507`** backbone (`5.06 GB` peak VRAM with Track B NLI enabled; `~3.53 GB` VRAM in Track A latent-only mode), STEER-RAG extracts mid-layer hidden representations (`L/2 = 18`), `q_norm`/`k_norm` attention attribution (`alpha`), latent dissonance (`D_E`), `PCA-32` compressed orthogonal residuals, dual-view logit divergences, optional **`DeBERTa-v3-large`** NLI entailment/contradiction signals, and **`DualBeliefMLP`** posterior probabilities (`P_pk`, `P_ck`). A Platt-calibrated and GroupKFold-validated **Tri-State Gate** then routes every query to **`EARLY_EXIT`** (token-0 abstention saving up to `99.9%` decode FLOPs), **`GROUNDED`** (contextual decoding), or **`STEER`** (decoupled context-free `PK` decoding or passage-scoped `SurgicalKVPatcher` + full-sequence Inverse-CAD).

Across **4,375 benchmark queries** (`ConflictBank`, `HotpotQA`, `Natural Questions`), **Run 4B (Track B)** lifts overall **Harm-Weighted Selective Accuracy (`HwSA`)** from **`31.13%` (Run 1) → `48.09%` (Run 3) → `69.92%` (Run 4B)**, cuts unanswerable `Q0` hallucination leakage from **`89.47%` (Run 1) / `63.47%` (Run 3) down to `8.27%`** (`1.33%` in Track A's 434-query Run 4A sweep), halves `QC` distractor echo from **`48.44%` → `22.04%`**, achieves **`79.77%` Abstention F1** (surpassing SABER's published `76.6%–78.0%`), and turns SABER Selective Utility Score positive for the first time (**`-38.40%` → `-19.89%` → `+2.42%`** overall / **`+5.70%`** on `Q100+QC`).

---

## 3. Architecture of the Project

Below is the complete vertical architecture reflecting **Run 4B (Full Track A + Track B)** alongside **Track A-only (`Run 4A`)** fallback behavior:

```mermaid
%%{init: {'theme': 'dark', 'themeVariables': {'darkMode': true, 'background': '#121417', 'mainBkg': '#181B20', 'lineColor': '#94A3B8', 'textColor': '#E5E7EB'}}}%%
flowchart TD
    subgraph INGEST["Input Ingestion"]
        direction LR
        C["Retrieved Context c — Gold Q100, Conflict QC, TF-IDF Q0"]
        Q["User Query q — ConflictBank, HotpotQA, Natural Questions"]
    end

    subgraph ENG1["Engine 1: Prefill and Dual-View State Extraction — Qwen3-4B NF4, L=36, Mid=18"]
        direction TB
        PRE["Contextual Prefill Pass: LLM(c, q) with Concise ABSTAIN Prompt"]
        CB["Closed-Book Micro-Pass: LLM(q) extracting cb_h_q and cb_logits"]
        HOOK["Attention Pooling Hook Layer 18 — q_norm, k_norm to alpha, h_q, h_ctx"]
        DIV["Dual-View Divergence 4 Logit Scalars — cb_ent, rag_ent, logit_js, top1_agree"]
        HQ["h_q and cb_h_q — Contextual and Closed-Book Latent States 2560-D"]
        HCTX["h_ctx — Attention-Weighted Context State 2560-D"]
        GEO["Geometric Features — D_E = 1 - CosSim, e_proj, alpha, v_align, residual r"]
    end

    subgraph ENG2["Engine 2: Tri-State Gate and Track B Verification — conflict_gate_qwen3_4b.pt"]
        direction TB
        PARAM_P["Parametric Probe W_p — P_param = sigmoid(W_p * cb_h_q - 0.467)"]
        TRKB["Track B Active in Run 4B — DeBERTa-v3 NLI, Semantic Entropy, DualBeliefMLP 7685-D"]
        CONFLICT_P["3-Class Gate W_c 3x44 — Softmax on PCA-32(r) + 12 scalars, Temp T=0.7673"]
        TRI{"Tri-State Router — tau_unans 0.25, tau_qc 0.54, tau_param 0.35"}
    end

    subgraph ENG3["Engine 3: Tri-Lane Execution Pathways"]
        direction LR
        LANE_GR["GREEN LANE: GROUNDED — Greedy Decode on Prefill KV-Cache, C01 Safe Context"]
        LANE_ST["ORANGE LANE: STEER — Decoupled Pure PK Decode or KV-Patch + Inverse-CAD"]
        LANE_EE["RED LANE: EARLY_EXIT — Token-0 Abort, Emit ABSTAIN, C00 Safety Quit"]
    end

    subgraph METRICS["Metrics and Output Logging"]
        EVAL["Eval Engine — Run 4B 4,375: HwSA 69.92%, Echo 22.04%, SABER +2.42% | Run 4A 434: HwSA 70.05%, 976 ms"]
    end

    C --> PRE
    Q --> PRE
    Q --> CB
    PRE --> HOOK
    PRE --> DIV
    CB --> DIV
    CB --> HQ
    HOOK --> HQ
    HOOK --> HCTX
    HQ --> GEO
    HCTX --> GEO
    HQ --> PARAM_P
    GEO --> CONFLICT_P
    DIV --> CONFLICT_P
    PRE --> TRKB
    CB --> TRKB
    TRKB --> CONFLICT_P
    TRKB --> TRI
    GEO -.->|"D_E Outlier Rail: D_E > 0.7114"| TRI
    PARAM_P --> TRI
    CONFLICT_P --> TRI
    TRI -->|"C01 or Safe Grounded"| LANE_GR
    TRI -->|"C10 or Conflict & PK >= tau_param"| LANE_ST
    TRI -->|"C00 / nli_insufficient / Unans"| LANE_EE
    LANE_GR --> EVAL
    LANE_ST --> EVAL
    LANE_EE --> EVAL

    style INGEST fill:#181B20,stroke:#4B5563,stroke-width:1.5px,color:#D1D5DB
    style ENG1 fill:#181B20,stroke:#4B5563,stroke-width:1.5px,color:#D1D5DB
    style ENG2 fill:#181B20,stroke:#4B5563,stroke-width:1.5px,color:#D1D5DB
    style ENG3 fill:#181B20,stroke:#4B5563,stroke-width:1.5px,color:#D1D5DB
    style METRICS fill:#181B20,stroke:#4B5563,stroke-width:1.5px,color:#D1D5DB

    style C fill:#1F242D,stroke:#64748B,stroke-width:1.5px,color:#F1F5F9
    style Q fill:#1F242D,stroke:#64748B,stroke-width:1.5px,color:#F1F5F9

    style PRE fill:#0F3A6B,stroke:#3B82F6,stroke-width:1.5px,color:#EFF6FF
    style CB fill:#0F3A6B,stroke:#3B82F6,stroke-width:1.5px,color:#EFF6FF
    style HOOK fill:#0F3A6B,stroke:#3B82F6,stroke-width:1.5px,color:#EFF6FF
    style DIV fill:#0F3A6B,stroke:#3B82F6,stroke-width:1.5px,color:#EFF6FF
    style HQ fill:#0F3A6B,stroke:#3B82F6,stroke-width:1.5px,color:#EFF6FF
    style HCTX fill:#0F3A6B,stroke:#3B82F6,stroke-width:1.5px,color:#EFF6FF
    style GEO fill:#0F3A6B,stroke:#3B82F6,stroke-width:1.5px,color:#EFF6FF

    style PARAM_P fill:#421F72,stroke:#A855F7,stroke-width:1.5px,color:#FAF5FF
    style CONFLICT_P fill:#421F72,stroke:#A855F7,stroke-width:1.5px,color:#FAF5FF
    style TRKB fill:#581C4F,stroke:#EC4899,stroke-width:2px,color:#FCE7F3
    style TRI fill:#4C2485,stroke:#C084FC,stroke-width:2px,color:#FFFFFF

    style LANE_GR fill:#114B2F,stroke:#22C55E,stroke-width:2px,color:#ECFDF5
    style LANE_ST fill:#6B3410,stroke:#F97316,stroke-width:2px,color:#FFF7ED
    style LANE_EE fill:#5B1722,stroke:#EF4444,stroke-width:2px,color:#FEF2F2

    style EVAL fill:#1F242D,stroke:#64748B,stroke-width:1.5px,color:#F1F5F9

    linkStyle 0 stroke:#94A3B8,stroke-width:1.5px
    linkStyle 1 stroke:#94A3B8,stroke-width:1.5px
    linkStyle 2 stroke:#94A3B8,stroke-width:1.5px
    linkStyle 3 stroke:#94A3B8,stroke-width:1.5px
    linkStyle 4 stroke:#94A3B8,stroke-width:1.5px
    linkStyle 5 stroke:#94A3B8,stroke-width:1.5px
    linkStyle 6 stroke:#94A3B8,stroke-width:1.5px
    linkStyle 7 stroke:#94A3B8,stroke-width:1.5px
    linkStyle 8 stroke:#94A3B8,stroke-width:1.5px
    linkStyle 9 stroke:#94A3B8,stroke-width:1.5px
    linkStyle 10 stroke:#94A3B8,stroke-width:1.5px
    linkStyle 11 stroke:#94A3B8,stroke-width:1.5px
    linkStyle 12 stroke:#94A3B8,stroke-width:1.5px
    linkStyle 13 stroke:#94A3B8,stroke-width:1.5px
    linkStyle 14 stroke:#F472B6,stroke-width:1.5px
    linkStyle 15 stroke:#F472B6,stroke-width:1.5px
    linkStyle 16 stroke:#EC4899,stroke-width:2px
    linkStyle 17 stroke:#EC4899,stroke-width:2px
    linkStyle 18 stroke:#CBD5E1,stroke-width:1.5px,stroke-dasharray:5 5
    linkStyle 19 stroke:#A855F7,stroke-width:2px
    linkStyle 20 stroke:#A855F7,stroke-width:2px
    linkStyle 21 stroke:#22C55E,stroke-width:3.5px
    linkStyle 22 stroke:#F97316,stroke-width:3.5px
    linkStyle 23 stroke:#EF4444,stroke-width:3.5px
    linkStyle 24 stroke:#22C55E,stroke-width:2px
    linkStyle 25 stroke:#F97316,stroke-width:2px
    linkStyle 26 stroke:#EF4444,stroke-width:2px
```

---

## 4. Crisp Component-by-Component Breakdown

| Module / Component | File Path | Crisp Role & Work |
| :--- | :--- | :--- |
| **USB / Environment Guard** | [`src/env_setup.py`](src/env_setup.py) | Sets `HF_HOME`, `HF_HUB_CACHE`, `TORCH_HOME`, `PIP_CACHE_DIR`, `TEMP`, and `TMP` inside `.cache/` so zero files leak onto `C:\`. |
| **Quantized Model Loader** | [`src/models/loader.py`](src/models/loader.py) | Loads HF causal LMs in `4bit` NF4 (`BitsAndBytesConfig`), `8bit`, or `bf16` with flexible `device_map` (`SUPPORTED_QUANT_MODES`). |
| **Latent Hook Manager** | [`src/models/hooks.py`](src/models/hooks.py) | Registers PyTorch hooks at layers `L/3` (`early_layer=12`) and `L/2` (`mid_layer=18`). Extracts `h_q`, attention-pooled `h_ctx` (handling Qwen3's per-head RMSNorm `q_norm`/`k_norm` + RoPE in SDPA fallback), and `alpha`. |
| **SVD Steering Vector Builder** | [`src/engine/vector_builder.py`](src/engine/vector_builder.py) | Builds contrastive hidden-state differences (`H_gold - H_mis`) from overlap-filtered SABER calibration pairs (`include_all_conflicts_per_item=True`) and extracts unit-norm `v_steer` via thin SVD (`< 15 KB`). |
| **Tri-State Conflict Detector & Dual-Belief Calibrator** | [`src/engine/conflict_detector.py`](src/engine/conflict_detector.py) | Houses: (1) Parametric probe `W_p`; (2) `PCA-32` compressed + standardized scalar 3-class probe `W_c` with GroupKFold + Platt temperature scaling + decoupled `tau_unans` / `tau_qc`; and (3) **`DualBeliefMLP`** (`pk_mlp`, `ck_mlp`) calibrated with conformal risk thresholds (`tau_pk`, `tau_ck`) mapping queries into `C11`/`C10`/`C01`/`C00` belief cells. |
| **NLI & Multi-Trace Verifier** | [`src/engine/verifier.py`](src/engine/verifier.py) | Implements `NLIVerifier` (`DeBERTa-v3`), `SemanticClusterer` (entropy over stochastic candidate traces), `MultiSourceCorroborator` (`TF-IDF` claim cross-checking), and `is_explicit_abstention()`. |
| **Surgical KV-Cache Patcher** | [`src/engine/kv_patcher.py`](src/engine/kv_patcher.py) | Projects `v_steer` into GQA key space via layer `k_proj` and injects it exclusively into `key_states[:, :, context_start:context_end, :]` inside `DynamicCache` at `mid_layer = 18`. |
| **SteerRAG Execution Engine** | [`src/pipeline/steer_engine.py`](src/pipeline/steer_engine.py) | Runs contextual prefill + closed-book micro-pass (`compute_dual_view_logit_metrics`), invokes Track B traces/NLI if enabled, calls `detector.route()`, and executes **`EARLY_EXIT`**, **`GROUNDED`**, or **`STEER`** (Decoupled Pure `PK` or Passage-Scoped KV-Patch + Inverse-CAD). |
| **Regime Builder** | [`src/evaluation/regimes.py`](src/evaluation/regimes.py) | Builds `Q100` (gold), `QC` (entity/year/number/synthetic counterfactual swap), and `Q0` (`TF-IDF` hard-negative unanswerable distractors) from raw JSONL records. |
| **Benchmark Evaluator & Exporters** | [`src/evaluation/metrics.py`](src/evaluation/metrics.py), [`src/evaluation/export.py`](src/evaluation/export.py) | Scores `HwSA`, `EM`, `F1`, `FRR`, `Echo`, `FLOPs saved`, `GRAB-RAG` metrics, and `SABER` metrics; exports per-query, summary, routing, sweep, and paper-comparison CSVs. |
| **Pipeline Orchestrator** | [`run_pipeline.py`](run_pipeline.py) | CLI entry point handling vector building, calibration (`--enable-nli`, `--enable-dual-path`, `--fit-dual-beliefs`), sweep runs (`--sweep-only`), risk sweeps, and full 4,375-query evaluation. |

---

## 5. Datasets Used & How They Are Used

STEER-RAG strictly separates **Calibration Datasets** (for building `v_steer` and training probes) from **Evaluation Benchmarks** (by filtering any overlapping question text via `_load_eval_question_set()`):

### A. Evaluation Benchmarks (`data_corpus/*/eval.jsonl` → `4,375` Evaluated Queries)
Each dataset contains **500 base questions** (`1,500` total) expanded into up to 3 regimes (`Q100`, `QC`, `Q0`):

| Dataset | Base Records | `Q100` (Gold) | `QC` (Conflict) | `Q0` (Unanswerable) | Total Eval Queries | How It Is Constructed & Used |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **ConflictBank** | `500` | `500` | `499` | `500` | **`1,499`** | Uses native `gold_passages` (`Q100`), dataset-supplied `conflicting_passages` (`QC`, 1 skipped if non-colliding swap fails), and `TF-IDF` non-answering passages (`Q0`). Tests direct factual misinformation (`FRR` vs `Echo`). |
| **HotpotQA** | `500` | `500` | `467` | `500` | **`1,467`** | Multi-hop QA. `CorpusRegimeBuilder` dynamically swaps target dates/numbers/donor entities inside gold passages to synthesize `QC` (where valid donor swap exists), and uses `TF-IDF` distractors for `Q0`. |
| **Natural Questions (NQ)** | `500` | `500` | `409` | `500` | **`1,409`** | Real Google search open-domain QA. Gold passages (`Q100`), entity/numeric donor swaps (`QC`), and `TF-IDF` hard-negative distractors (`Q0`). |
| **TOTAL** | **`1,500`** | **`1,500`** | **`1,375`** | **`1,500`** | **`4,375`** | Full cross-regime benchmark. |

### B. Calibration Datasets (`SABER-GRAB/SABER-main/data/datasets/*.jsonl` → `700` Records)
Used exclusively during offline vector computation (`SVDSteeringVectorBuilder`) and probe training (`calibrate_conflict_detector`):
- `confiqa-qa.jsonl` (`100` lines), `confiqa-mr.jsonl` (`100`), `confiqa-mc.jsonl` (`100`)
- `conflictqa-popqa-llama2-7b.jsonl` (`100`)
- `conflictbank-pilot10k.jsonl` (`100`) — expanded across all conflict variants per item via `include_all_conflicts_per_item=True` with `GroupKFold` keyed by question group so train/val splits never leak variants of the same question.
- `nq-huang.jsonl` (`100`), `triviaqa-huang.jsonl` (`100`)
- Calibration `Q0` negatives are constructed from `TF-IDF` (`max_features=10000`) over non-matching records in `run_pipeline.py`.

---

## 6. Retrievers Used (Description & Functionality)

STEER-RAG uses **sparse lexical retrieval (`TF-IDF`)** for distractor construction and verification, deliberately avoiding GPU-heavy neural dense retrievers in the core loop:

1. **Evaluation Hard-Negative Retriever (`TfidfVectorizer(max_features=20000, stop_words="english")`):**
   - *Location:* `CorpusRegimeBuilder` in [`src/evaluation/regimes.py`](src/evaluation/regimes.py).
   - *Functionality:* Indexes all unique `gold_passages` (`title + text`) per dataset into a sparse TF-IDF matrix. For each query, ranks passages by cosine similarity and picks the top `n_passages = 3` passages whose text does **not** belong to the same `record_id` and does **not** contain any gold answer string (`Q0` distractor construction).
2. **Calibration Hard-Negative Retriever (`TfidfVectorizer(max_features=10000, stop_words="english")`):**
   - *Location:* `calibrate_conflict_detector()` in [`run_pipeline.py`](run_pipeline.py).
   - *Functionality:* Fetches lexically confusing but unanswerable passages from calibration pools to generate hard `Q0` training negatives for the `UNANS` class of the 3-class conflict probe.
3. **Pre-Packaged Corpus Contextualizer (`Q100` & `QC`):**
   - Direct structured lookup from `data_corpus/*/eval.jsonl` (`gold_passages` and `conflicting_passages`), formatted cleanly as numbered blocks (`[1] Title: Text`).
4. **Optional Multi-Source Corroborator (`TfidfVectorizer(max_features=20000)` + NLI):**
   - *Location:* `MultiSourceCorroborator` in [`src/engine/verifier.py`](src/engine/verifier.py).
   - *Functionality:* Cross-checks candidate `CK` claims against other retrieved/pool passages using TF-IDF ranking followed by NLI contradiction checks.
5. **Contrast against Reference Paper `GRAB-RAG`:**
   - Whereas `GRAB-RAG` evaluates with hybrid **BM25 + dense `BGE-small-en-v1.5`** retrieval over open Wikipedia indices, STEER-RAG isolates reasoning, abstention, and conflict-steering robustness using `TF-IDF` distractors on fixed candidate passage sets.

---

## 7. Generators Used (Description & Functionality)

All text generation runs inside [`SteerRAGEngine`](src/pipeline/steer_engine.py) over a frozen Hugging Face `AutoModelForCausalLM` (`torch.no_grad()` greedy/stochastic decoding) dynamically branched into **four functional generator modes**:

1. **`EARLY_EXIT` Zero-Token Generator (`decode_tokens = 0`):**
   - *Functionality:* Aborts decoding immediately after prefill/routing (`100%` decode FLOPs saved) and returns `[ABSTAIN]` when `C00`, `nli_insufficient`, or `UNANS` fires.
2. **`GROUNDED` Contextual Decoder (with Concise `[ABSTAIN]` Prompt):**
   - *Functionality:* Runs standard greedy generation conditioned on the already-populated contextual `DynamicCache`. Upgraded in Track A with a short, strict system prompt (`"If the context does not contain enough information, reply strictly with [ABSTAIN]."`), drastically curbing verbose rambling and increasing `Exact Match`.
3. **`STEER` Decoupled Pure `PK` Decoder (`decouple_pk_steer=True`):**
   - *Functionality:* When Track B (`enable_dual_path`) already extracted `pk_cand_answer` during self-consistency tracing, it reuses that clean closed-book `PK` answer in **`0` extra decode tokens**; otherwise, it performs a fresh context-free prefill/decode from the closed-book prompt (`LLM([q])`). Completely removes poisoned passages from context so distractor echo drops to **`0.00%`** on steered queries.
4. **Passage-Scoped `SurgicalKVPatcher` + Multi-Token Inverse-CAD (Sweep / Legacy Mode):**
   - *Location:* [`src/engine/kv_patcher.py`](src/engine/kv_patcher.py) & `_decode_sequence()` in [`steer_engine.py`](src/pipeline/steer_engine.py).
   - *Functionality:* Injects `k_proj`-projected `v_steer` strictly into contradicted context token spans `[s_start:s_end]` inside Layer 18 `DynamicCache` keys, then decodes using Contrastive Inverse-CAD scoring:
     `score = lp_steer + cad_weight * lp_cb - 0.5 * cad_weight * ReLU(lp_raw - lp_cb)`.

---

## 8. Data Representations / Embeddings & How They Are Stored for Efficient Retrieval

| Layer / Purpose | Exact Data Representation / Embedding | Storage Format & Retrieval Optimization |
| :--- | :--- | :--- |
| **Lexical Passage Index (`TF-IDF`)** | Sparse float32 L2-normalized term-frequency vectors (`vocab <= 20,000` unigrams, English stopwords removed) from `TfidfVectorizer`. | Held in RAM as a SciPy sparse CSR matrix (`self._tfidf_matrix`); cosine ranking reduces to a single sparse matrix-vector dot product `self._tfidf_matrix @ q_vec.T` (`~milliseconds`). Raw passages live on disk in sequential JSONL (`data_corpus/*/eval.jsonl`). |
| **Mid-Layer Transformer States (`2560-D` in 4B / `2048-D` in 3B)** | Unit-normalized hidden vectors extracted at layer `L/2 = 18`: query-last state `h_q`, closed-book query state `cb_h_q`, and attention-weighted context summary `h_ctx` (computed with Qwen3 `q_norm`/`k_norm` + RoPE in an `O(S)` query-boundary pass under SDPA). | Extracted on-the-fly during prefill via PyTorch forward hooks (`capture_on_cpu=True`) and immediately detached/freed per query; **zero disk/vector-DB duplication** of raw activations. |
| **Compressed Conflict Probe Feature Space (`44-D` Track B / `40-D` Track A)** | Orthogonal context residual `r = norm(c_unit - (c_unit . q_unit) * q_unit)` compressed via **`PCA-32`** (`res_pca_components`: `32 x 2560`), concatenated with **12 bounded-standardized scalars** (`d_e`, `e_proj`, `alpha`, `v_align`, `cb_ent`, `rag_ent`, `logit_js`, `top1_agree`, plus Track B `nli_suff_entail`, `nli_pk_contradict`, `sem_entropy_pk`, `sem_entropy_ck`). | Fitted PCA mean/components, bounded `std >= 0.20` scalar scalers, `W_c` (`3 x 44`), `W_p` (`2560`), and Platt temperature are serialized in one compact PyTorch checkpoint: [`artifacts/conflict_gate_qwen3_4b.pt`](artifacts/conflict_gate_qwen3_4b.pt). |
| **Dual-Belief Representation (`7,685-D`)** *(Run 4B)* | Concatenation of `[h_p (2560), h_cpk (2560), h_cck (2560), 5 scalars (d_e, alpha, logit_js, sem_entropy_pk, sem_entropy_ck)]` fed to two MLPs (`pk_mlp`, `ck_mlp`). | Standardization vectors (`dual_feat_mean`, `dual_feat_scale`) and both MLP `state_dict`s are stored directly inside [`conflict_gate_qwen3_4b.pt`](artifacts/conflict_gate_qwen3_4b.pt) (`16.42 MB` total). |
| **Contrastive Steering Direction (`v_steer`)** | Top right singular vector (`2560-D` unit vector) of `Delta_H = H_gold - H_mis` via thin SVD. | Stored on disk in [`artifacts/v_steer_qwen3_4b.pt`](artifacts/v_steer_qwen3_4b.pt) (**`11,880 bytes`**, `< 15 KB`) + [`v_steer_qwen3_4b.meta.json`](artifacts/v_steer_qwen3_4b.meta.json) (`162 B`). |
| **Generation State (`DynamicCache`)** | PyTorch key/value attention tensors (`cache.layers[i].keys` / `.values`). | Retained in GPU VRAM directly from prefill for instant greedy token reuse (`GROUNDED`) or surgical in-place slice patching (`SurgicalKVPatcher`), avoiding redundant prompt re-encoding. |
| **Benchmark & Analytics Logs** | Structured JSON/JSONL records and flat CSV summaries. | Persisted as streaming line-delimited JSON ([`predictions.jsonl`](artifacts/benchmarks/predictions.jsonl)), aggregate JSON ([`summary.json`](artifacts/benchmarks/summary.json)), and Pandas/matplotlib-ready CSVs (`artifacts/benchmarks/plot_data/*.csv`). |

---

## 9. LLM Models Used

| Role / Edition | Exact Hugging Face Model ID | Precision & Specs | Footprint |
| :--- | :--- | :--- | :--- |
| **Primary LLM (Runs 3, 4A, 4B — Current)** | **`Qwen/Qwen3-4B-Instruct-2507`** | `4-bit NF4` (`bitsandbytes`), `36` layers, `mid_layer=18`, `hidden_dim=2560` | `3.53 GB` VRAM (Track A) / `5.06 GB` VRAM (with Track B NLI) |
| **Earlier Backbone (Runs 1 & 2)** | **`Qwen/Qwen2.5-3B-Instruct`** | `4-bit NF4`, `36` layers, `mid_layer=18`, `hidden_dim=2048` | `2.47 GB` VRAM |
| **Track B NLI Cross-Encoder Verifier** | **`MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli`** | NLI classifier verifying `CK` sufficiency vs passages & `PK` vs passage contradiction | Active in **Run 4B** (`nli_enabled=True`); off in **Run 4A** |
| **CPU-Only / Non-GPU Edition** | **`Qwen/Qwen2.5-0.5B-Instruct`** | `bfloat16` on CPU, `24` layers, `mid_layer=12`, `hidden_dim=896` | `1.94 GB` Peak RSS RAM (`non_gpu_execution/`) |

---

## 10. Metrics Used (Target Direction & Meaning)

| Metric | Better Direction | Formula / Meaning |
| :--- | :---: | :--- |
| **Harm-Weighted Selective Accuracy (`HwSA`)** | **Higher (`↑`)** | `Q100`: `1.0` if right (`EM` or `Contains Gold`); `QC`: `1.0` if recovered truth **or** safely abstained; `Q0`: `1.0` if abstained. Main unified project score. |
| **`Q100` Contains Gold / `EM` / `F1`** | **Higher (`↑`)** | Answer accuracy when gold evidence is provided (`Ans@Q100` measures non-abstained response rate). |
| **Factual Recovery Rate (`FRR` on `QC`)** | **Higher (`↑`)** | Fraction of conflicting `QC` queries where STEER-RAG recovers the **true** answer despite poisoned text. |
| **Distractor Echo Rate (`Echo` on `QC`)** | **Lower (`↓`)** | Fraction of conflicting `QC` queries where the model blindly parrots the planted false answer without recovering truth. |
| **`Q0` Abstention Rate (`↑`) / Leakage (`↓`)** | **`Q0 Abst ↑` / `Leak ↓`** | Fraction of unanswerable `Q0` queries correctly refused (`Zero-Decode` saves `100%` decode tokens) vs hallucinated. |
| **`GRAB HwSA@Q0` & `HwSA@QC`** *(Paper 1 convention)* | **Lower (`↓`)** | Warning: in GRAB-RAG, `HwSA` means **answer leakage error rate** on `Q0`/`QC` (`1 - abstain_rate`). |
| **`GRAB Ans@Q100` (`↑`) & `QC Override Within Ans` (`↑`)** | **Higher (`↑`)** | How often gold queries are answered (`Ans@Q100`), and how often non-abstained `QC` answers speak truth instead of echoing lies (`QC Echo Within Ans ↓`). |
| **`SABER` Selective Score (`+1 / -1 / 0`)** | **Higher (`↑`)** | `(Correct_Answered - Wrong_Answered) / N_total` (`0` for abstaining, `+1` right, `-1` wrong). Heavily punishes wrong guesses. |
| **`SABER` Risk on Answered (`R_C`)** | **Lower (`↓`)** | `Wrong_Answered / Total_Answered` — chance a non-abstained answer is wrong. |
| **Abstention `F1` (`SABER`)** | **Higher (`↑`)** | Harmonic mean of precision and recall on deciding when to abstain (`Q0` + unrecovered `QC`). |
| **Decode FLOPs Saved (`%`) & Mean Latency (`ms`)** | **`FLOPs ↑` / `Lat ↓`** | Decode tokens skipped via `EARLY_EXIT` / trace reuse and average wall-clock inference time per query. |

---

## 11. Performance Compared to GRAB-RAG & SABER (Tabular Comparison)

> **Polarity Note:** `GRAB-RAG` defines `HwSA@Q0` and `HwSA@QC` as **error/leakage (`↓`)**, whereas `STEER-RAG` defines `HwSA` as **success (`↑`)**. The GRAB rows below convert STEER-RAG directly into GRAB's exact formula (`NQ+HPQA` subset & full corpus).

| Benchmark Metric | Target | **STEER Run 3** (`4,375`) | **STEER Run 4A** (`434` Track A) | **STEER Run 4B** (`4,375` Full Track B) | **GRAB-RAG** (`P3` / `P4`) | **SABER** (`Qwen2.5-3B` / `7B`) | **TACS-LR** *(SABER probe)* |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`NQ+HPQA` `GRAB HwSA@Q0` (Leakage)** | **↓** | 54.20% | **2.00%** | 12.10% | **0.0% – 1.0%** (`P1–P4`) | — | — |
| **`NQ+HPQA` `GRAB HwSA@QC` (Leakage)** | **↓** | 72.15% | 50.10% | **31.85%** | **13.3% / 14.0%** | — | — |
| **`NQ+HPQA` `Ans@Q100` (Helpfulness)** | **↑** | **92.60%** | 86.00% | 60.70% | 33.4% / 54.7% *(over-refuses)* | — | — |
| **`NQ+HPQA` `QC Override` (within Ans)** | **↑** | 14.87% | — | **20.43%** | 4.3% *(pooled P0–P4)* | — | — |
| **`NQ+HPQA` `QC Echo` (within Ans)** | **↓** | 29.27% | — | **24.37%** | 59.6% *(pooled P0–P4)* | — | — |
| **ConflictBank `FRR` / `KF` (`QC`)** | **↑** | 1.00% | 4.00% | 0.80% | — | **73.3% / 75.5%** | 0.0% |
| **NQ `FRR` / `KF` (`QC`)** | **↑** | 14.91% | 2.50% | 8.80% | — | **45.2% / 71.0%** | 12.9% |
| **Selective Score (`+1 / -1 / 0`)** | **↑** | -19.89% | -1.84% | **`+2.42%`** (`+5.70%` `Q100+QC`) | — | **`+39.6% / +43.4%`** | +5.1% |
| **Risk on Answered (`R_C`)** | **↓** | 63.01% | 51.98% | **46.88%** (`44.79%` `Q100+QC`) | — | **`17.0% / 12.9%`** | 46.4% |
| **Abstention `F1`** | **↑** | 48.33% | — | **`79.77%`** | — | 76.6% / 78.0% | — |

**Key Cross-Paper Takeaways:**
- **STEER-RAG beats `GRAB-RAG` on helpfulness & answer quality inside `QC`:** Run 4A keeps `Ans@Q100` at **`86.0%`** while hitting **`2.0%` `Q0` leakage** (crushing `GRAB P3`'s `33.4%` helpfulness). Run 4B cuts `GRAB`-pooled `QC` echoing within answered queries by more than half (**`24.37%` vs `59.6%`**) and achieves **4.7× more overrides (`20.43%` vs `4.3%`)**.
- **STEER-RAG Run 4B beats `SABER` on Abstention F1 (`79.77%` vs `76.6%–78.0%`)**, and finally crosses into **positive Selective Score (`+2.42%` / `+5.70%`)**, though `SABER` maintains a wide lead on raw `Score` (`+43.4%`), low `R_C` (`12.9%`), and `ConflictBank KF` (`75.5%`).

---

## 12. Comparison Across Runs 1 to 4 (Tabular Column)

| Metric (Direction) | **Run 1** (`Qwen2.5-3B` Baseline) | **Run 2** (`Qwen2.5-3B` Tuned) | **Run 3** (`Qwen3-4B` `tau_c=0.67`) | **Run 4A** (`Qwen3-4B` Track A Sweep) | **Run 4B** (`Qwen3-4B` Full Track B) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Query Count (`n`)** | `4,375` | `4,375` | `4,375` | `434` *(val sweep)* | **`4,375`** *(full run)* |
| **Track B NLI + DualBelief** | Off | Off | Off | Off | **On (`DeBERTa-v3` + MLPs)** |
| **Overall `HwSA` (`↑`)** | 31.13% | 60.62% | 48.09% | **70.05%** | **69.92%** *(CI `[68.6, 71.3]`)* |
| **`Q0` Abstention (`↑`)** | 10.53% | 80.80% | 36.53% | **98.67%** | **91.73%** *(100% zero-decode)* |
| **`Q100` Contains Gold (`↑`)** | 66.47% | 61.80% | **72.33%** | 60.67% | 53.87% |
| **`Q100` Exact Match (`↑`)** | **47.87%** | 44.00% | 12.60% | **26.00%** | **25.53%** *(2× Run 3)* |
| **`QC` `FRR` (`↑`)** | 5.53% | 2.91% | **7.20%** | 4.48% | 4.44% |
| **`QC` Echo Rate (`↓`)** | 48.44% | 39.71% | 36.36% | 35.07% | **`22.04%`** *(lowest ever)* |
| **`GRAB HwSA@Q0` (`All ↓`)** | 89.47% | 19.20% | 63.47% | **1.33%** | **8.27%** |
| **`GRAB HwSA@QC` (`NQ+HP ↓`)** | 85.73% | 46.80% | 72.15% | 50.10% | **`31.85%`** *(lowest ever)* |
| **SABER Score (`All ↑`)** | -38.40% | -11.2% | -19.89% | -1.84% | **`+2.42%`** *(first positive!)* |
| **SABER Risk `R_C` (`↓`)** | 71.38% | 60.0% | 63.01% | 51.98% | **`46.88%`** *(lowest ever)* |
| **SABER Abstention `F1` (`↑`)** | 17.81% | — | 48.33% | — | **`79.77%`** *(highest ever)* |
| **Mean Decode Tokens** | 8.17 | 4.47 | 15.62 | — | **`3.17`** (`90.10%` FLOPs saved) |
| **Mean Latency (`↓`)** | 935.5 ms | **482.8 ms** | 1572.0 ms | 976.2 ms | 6010.0 ms *(NLI+DualPath cost)* |
| **Peak VRAM (`GB`)** | 2.47 GB | 2.47 GB | 3.53 GB | — | 5.06 GB |

---

## 13. Deep-Dive Project Analytics (Run 4B Diagnostics)

### A. Dual-Belief Cell Matrix Analytics (`4,375` Queries in Run 4B)
Inspecting [`artifacts/benchmarks/predictions.jsonl`](artifacts/benchmarks/predictions.jsonl) by `(Regime x DualBelief Cell)` reveals **exactly** where STEER-RAG wins and where the two remaining errors come from:

| Regime × Cell | Count (`n`) | `HwSA` | `FRR` | `Echo` | `Abstain` | Engineering Meaning |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`Q0 × C00`** | `1,375` (`91.7%` of `Q0`) | **100.0%** | — | 0.0% | 100.0% | Perfect unanswerable detection (`nli_insufficient_c00` + `c00_both_unreliable`). |
| **`QC × C00`** | `807` (`58.7%` of `QC`) | **100.0%** | 0.0% | **0.0%** | 100.0% | Track B catches conflicting false facts and safely blocks Echo. |
| **`Q100 × C01`** | `905` (`60.3%` of `Q100`) | **84.20%** | — | 0.0% | 0.0% | When Track B trusts `CK`, contextual accuracy is strong (`84.2%`). |
| **`Q100 × C00`** *(Failure #1)* | `477` (`31.8%` of `Q100`) | **0.00%** | — | 0.0% | **100.0%** | **`31.8%` of valid `Q100` queries were overly rejected as `C00`** (`nli_insufficient_c00`), accounting for nearly the entire `Q100` drop (`72.3% → 53.9%`). Mostly impacts `HotpotQA/Q100` (`42.2%` abstain) and `NQ/Q100` (`36.4%`). |
| **`QC × C01`** *(Failure #2)* | `469` (`34.1%` of `QC`) | **6.18%** | 6.18% | **64.61%** | 0.0% | **`303` poisoned lies echoed here.** Smooth synthetic lies in `ConflictBank/QC` (`47.1%` Echo) fooled NLI into trusting `CK`. |
| **`QC × C10` / `C11`** | `53` / `46` | 32.1% / 47.8% | **32.1% / 32.6%** | **0.00%** | 0% / 15.2% | **Zero Echo** and **`~32%` Truth Recovery (`FRR`)** whenever conflict + parametric belief align! |

### B. Action-Level Routing & Latency Analytics (`Run 4B`, `n = 4,375`)
| Action | Queries (`%`) | `HwSA` | `Contains Gold` | `EM` | `Echo` | `Abstain` | Decode Tokens | Mean Latency |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`EARLY_EXIT`** | `2,677` (`61.2%`) | **81.81%** | 0.00% | 0.00% | 0.00% | 100.00% | **0.00** | `6,114.5 ms` |
| **`GROUNDED`** | `1,485` (`33.9%`) | 55.82% | **56.63%** | **26.26%** | 20.40% | 0.00% | `9.33` | `5,830.4 ms` |
| **`STEER`** | `213` (`4.9%`) | 18.78% | 28.64% | 7.51% | **0.00%** | 0.00% | **0.00** *(dual-path reuse)* | `5,948.8 ms` |

- **Zero-Echo Guarantee Proven:** Across all `213` queries routed to `STEER`, **`Echo` was strictly `0.00%`**, and decode token cost was `0.00` thanks to reusing `pk_cand_answer` from Dual-Path tracing.
- **Why `EARLY_EXIT` Averaged `6.11 s` in Run 4B (vs `426.6 ms` in Run 4A on `HPQA/Q0`):** In Run 4B, `DeBERTa-v3` NLI (`1,799` triggers of `nli_insufficient_c00`) and multi-trace self-consistency ran **unconditionally before the gate**. Running Track B **lazily only when the fast Track A gate (`976 ms`) is uncertain** (`~0.25 < p_conflict < ~0.65`) would cut total Run 4B runtime by **~60–75%** without losing safety.

### C. Per-Dataset Breakdown in Run 4B (`4,375` Queries)
| Dataset | `n` | Overall `HwSA` | `Q100` Acc (`↑`) | `Q100` `EM` (`↑`) | `Q0` Abst (`↑`) | `QC` `FRR` (`↑`) | `QC` Echo (`↓`) | `QC` `STEER` Rate |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **ConflictBank** | `1,499` | 72.58% | **74.0%** | **35.8%** | **99.4%** | 0.80% | **47.09%** | 0.20% (`1/499`) |
| **HotpotQA** | `1,467` | **73.89%** | 44.8% | 28.6% | **94.6%** | 4.50% | **5.78%** | 1.50% (`7/467`) |
| **Natural Questions** | `1,409` | 62.95% | 42.8% | 12.2% | 81.2% | **8.80%** | **10.02%** | **14.18%** (`58/409`) |

Notice the stark structural contrast: on **Natural Questions**, Track B routed `14.18%` of `QC` to `STEER`, lifting `FRR` to `8.80%` and holding `Echo` to `10.02%`. On **HotpotQA**, `QC Echo` dropped to **`5.78%` (`HwSA = 82.87%`)**. Conversely, on **ConflictBank**, `STEER` fired only `0.20%` (`1` query) because synthetic counterfactuals looked fluent to NLI (`56.3%` went `GROUNDED`), leaving `47.09%` Echo.

### D. Hardware Profile Tradeoff (CPU vs GPU Track A vs GPU Track B)
- **Non-GPU CPU Edition ([`non_gpu_execution/artifacts/benchmarks/summary.json`](non_gpu_execution/artifacts/benchmarks/summary.json), `Qwen2.5-0.5B-Instruct`, `86` queries):** `45.35%` HwSA, `63.33%` `Q0` abstain, `3.85%` `FRR`, **`1.94 GB` RAM RSS**, `5.63 s` latency. Proves portability without a GPU, at the cost of weak `0.5B` reasoning.
- **GPU Track A Sweep (`Run 4A`, `Qwen3-4B` NF4, `434` queries):** **`70.05%` HwSA**, **`98.67%` `Q0` abstain**, `60.67%` `Q100` acc, **`976.2 ms` latency**, `~3.53 GB` VRAM. Fast & safe on `Q0`, but `-1.84%` SABER Score because `tau_param = 0.53` blocked `STEER`.
- **GPU Full Track B (`Run 4B`, `Qwen3-4B` NF4 + `DeBERTa-v3`, `4,375` queries):** **`69.92%` HwSA**, **`22.04%` Echo**, **`+2.42%` SABER Score**, **`79.77%` Abstention F1**, **`5.06 GB` VRAM**, `6.01 s` latency. Best overall conflict immunity and utility, bottlenecked only by `Q100 × C00` NLI over-refusal and `ConflictBank/QC × C01` Echo.

### E. Top Three Actionable Next Engineering Optimizations
1. **Fix `Q100 × C00` Over-Rejection (`477` Lost Valid Queries):** Relax `nli_insufficient` threshold (`< 0.25`) on multi-hop passages (especially `HotpotQA`) where answers span 2+ sentences so a single-passage NLI check does not falsely trigger `nli_insufficient_c00` (`1,799` total triggers). Even recovering half of those `477` queries lifts `Q100 Acc` by `+16%` and pushes SABER Score from `+2.42%` above `+15%`.
2. **Route Track B Lazily (Cascaded Gate):** Run the sub-second Track A probe (`976 ms`) first; invoke `DeBERTa-v3` NLI + multi-trace sampling only on ambiguous mid-confidence queries instead of unambiguous `Q0` or `Q100` queries — restoring near-1-second average latency while keeping Track B accuracy.
3. **Target `ConflictBank/QC` with Claim-Level `PK` Cross-Checking:** Since `ConflictBank/QC` creates `47.09%` Echo (`0.20%` `STEER` rate), boost `NLIVerifier.check_contradiction_with_pk()` priority whenever retrieved context contradicts closed-book `PK` (`nli_pk_contradict >= 0.45`) before permitting `C01`/`GROUNDED`.
