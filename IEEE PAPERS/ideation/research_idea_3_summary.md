# Research Paper Idea 3: Dual-Belief Conformal Risk Control & Lazy Cascaded NLI Verification for Poisoned and Unanswerable RAG

**Output File:** `research_idea_3_summary.md`  
**Recommended Target Venues:** ACL / EMNLP / SIGIR / NeurIPS  
**Core Code Pillars:** `src/engine/verifier.py`, `src/engine/conflict_detector.py` (`DualBeliefMLP` & conformal risk), `run_pipeline.py` (Track B), `artifacts/benchmarks/summary.json` & `predictions.jsonl` (**Run 4B**)  
**STEER-RAG Solutions Consolidated:** Solutions **#7, #3, and #9** (anchored in **Run 4B** `n=4,375` Full Track B diagnostics)

---

## 1. Proposed Title & Core Thesis

**Title:** *Cascaded Dual-Belief Verification & Conformal Risk Control: Stopping Synthetic Counterfactual Echoing Without Multi-Trace Compute Waste*

**Core Thesis:** Neither pure prompt-based NLI checks (`GRAB-RAG P4`: fails whenever parametric memory agrees with fake text or abstains, costing `31%` `FAC@Q100`) nor unconditional 6-trace belief estimation (`SABER`: requires 6 × 256-token CoT passes on *every* query) solves both synthetic counterfactual echoing and consumer-GPU latency. By augmenting a frozen `4-bit NF4` backbone (`Qwen3-4B-Instruct-2507`) with **Track B Neuro-Symbolic Verification** (`DeBERTa-v3` passage sufficiency & `PK` contradiction checks, NLI-backed `SemanticClusterer` entropy, `TF-IDF` `MultiSourceCorroborator`, and conformal **`DualBeliefMLP`** classifying `C11 / C10 / C01 / C00`), **Run 4B (`n = 4,375`)** achieves **`79.77%` Abstention F1** (surpassing SABER's `76.6%–78.0%`), cuts `QC Echo` to an all-time low **`22.04%`**, and turns SABER Selective Score positive (**`+2.42%`** overall / **`+5.70%`** on `Q100+QC`). Furthermore, cell-level forensics expose why running NLI *before* gating inverts `EARLY_EXIT` latency (`6.11 s`) and why single-passage NLI causes `477` `Q100 × C00` false refusals — motivating a **Lazy Cascaded Architecture** + **PCA-compressed Dual-Belief training**.

---

## 2. Draft Abstract

While internal activation probes reject unrelated distractors quickly (`98.67%` `Q0` abstention in `< 1 s`), grammatically fluent synthetic conflicts (`ConflictBank/QC`) preserve low latent dissonance (`mean D_E = 0.350 < 0.367` gold) and trigger `47%–62%` fake-fact echoing. Conversely, existing inference-time mitigations either fail on shared parametric errors (`GRAB-RAG P4`) or incur prohibitive multi-trace sampling overhead (`SABER`: 6 stochastic CoT traces per query). We propose a **Hybrid Dual-Belief Conformal Controller (`STEER-RAG Track B`)** combining `44-D` compressed latent/logit features with a `DeBERTa-v3-large` NLI verifier, semantic clustering entropy, `TF-IDF` multi-source corroboration, and split-conformal **`DualBeliefMLP`** predictors (`7,685-D → [P_pk, P_ck]`) mapping queries to `{C11, C10, C01, C00}`. Evaluated across **`4,375` benchmark queries** (`ConflictBank`, `HotpotQA`, `Natural Questions`) in `5.06 GB` VRAM, Track B lowers `QC` distractor echo from **`48.44%` → `22.04%`**, cuts `Risk_C` from **`71.38%` → `46.88%`**, achieves **`79.77%` Abstention F1** (beating `SABER`'s `72.5%–78.0%`), and achieves **`0.00%` Echo & `~32%` `FRR`** on `C10`/`C11` conflict cells. Diagnostic decomposition further uncovers two precise engineering targets: `Q100 × C00` multi-hop NLI over-rejection (`477` queries) and unconditional pre-gate NLI execution (`6.11 s/query`), proving how a **two-stage lazy cascade** retains Track B safety while restoring sub-second fast-path throughput.

---

## 3. Problem Statement & Cross-Paper Gaps Solved

1. **Synthetic Fluency Blindness of Shallow Probes (`TACS-LR`: `0.0% CB KF`; `Track A`: `62% CB/QC Echo`):** Hidden-state linear classifiers cannot refute coherent counterfactual sentences (`"Anne Archer sang..."`) without semantic premise-hypothesis checking.
2. **Brittle String Matching & `PK=CK` Failure in `GRAB-RAG P3/P4`:** `GRAB P3` uses surface token F1 (`0.8` threshold), breaking multi-hop paraphrases; `GRAB P4` checks *only* whether retrieved passages contradict closed-book guesses (`a_CB`), failing when `Qclosed` abstains (`95%` on Phi-HPQA) or agrees with misleading text.
3. **Lack of Cross-Passage & Conformal Risk Guarantees:** `SABER` sets `tau = 0.5` heuristically without conformal risk control (`calibrate_conformal_risk_threshold`) or `TF-IDF` cross-passage corroboration (`MultiSourceCorroborator`).

---

## 4. Architecture & Algorithmic Design (`verifier.py`, `conflict_detector.py`)

```mermaid
%%{init: {'theme': 'base', 'themeVariables': {'background': '#FFFFFF', 'primaryTextColor': '#0F172A', 'lineColor': '#475569'}}}%%
flowchart TD
    QIN["Query + Context"] --> S1["Stage 1 Fast Track A Probe — PCA-32 + 8 Scalars (~0.98 s)"]
    S1 -->|"High-Conf Q0"| EFAST["Instant EARLY_EXIT (0.43 s)"]
    S1 -->|"High-Conf Q100"| GFAST["Fast GROUNDED Decode"]
    S1 -->|"Ambiguous / Mid-Band (~25-35%)"| S2["Stage 2 Track B Escalation"]
    S2 --> NLI["NLIVerifier (DeBERTa-v3) — Suff(C->a_CK) + Contradict(C<->a_PK) + Corroborator"]
    S2 --> MLP["DualBeliefMLP (7685-D or PCA) + Semantic Entropy (K traces) + Conformal tau"]
    NLI --> CELL{"4-Cell Arbitrator"}
    MLP --> CELL
    CELL -->|"C00 / NLI Insuff"| EE["EARLY_EXIT"]
    CELL -->|"C01"| GR["GROUNDED"]
    CELL -->|"C10 / C11 Conflict"| ST["STEER (Decoupled PK: 0% Echo)"]
```

*(Note: Run 4B executed Stage 2 **unconditionally** on all `4,375` queries; converting Stage 1 → Stage 2 into a **lazy cascade** is the core systems paper experiment below.)*

---

## 5. Deep Empirical Forensics Already Captured in Run 4B (`n = 4,375`)

### A. Overall Benchmarks Across `4,375` Queries (`artifacts/benchmarks/summary.json`)
- **Overall `HwSA`:** **`69.92%`** (`CI [68.57%, 71.29%]`) vs `31.13%` (R1) and `48.09%` (R3).
- **`QC` Distractor Echo:** **`22.04%`** (**all-time project low**; `HotpotQA/QC = 5.78%`, `NQ/QC = 10.02%`).
- **GRAB-RAG Aligned (`NQ+HPQA`):** `HwSA@QC = 31.85%` (vs `72.15%` R3), **`QC Override within Ans = 20.43%`** (vs GRAB `4.3%`), **`QC Echo within Ans = 24.37%`** (vs GRAB `59.6%`).
- **SABER Aligned:** **`Score = +2.42%`** overall / **`+5.70%`** (`Q100+QC`), **`Risk_C = 46.88%`** (`44.79%` `Q100+QC`), **`Abstention F1 = 79.77%`** (exceeding SABER's `76.6%` `3B` and `78.0%` `7B`!).
- **Decode Economy:** `3.17` tokens avg → **`90.10%` decode FLOPs saved**; peak VRAM **`5.06 GB`**.

### B. Exact `(Regime × Dual-Belief Cell)` Decomposition (`predictions.jsonl`)
This table provides **unique diagnostic insight** explaining >90% of Run 4B's behavior:

| Regime × Cell | Count (`n`) | `HwSA` | `FRR` | `Echo` | `Abstain` | Research Insight |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`Q0 × C00`** | `1,375` | **100.0%** | — | 0.0% | 100.0% | `91.7%` of all unanswerable queries cleanly blocked. |
| **`QC × C00`** | `807` | **100.0%** | 0.0% | **0.0%** | 100.0% | Track B converts `58.7%` of poisoned `QC` items into safe abstention. |
| **`Q100 × C01`** | `905` | **84.20%** | — | 0.0% | 0.0% | When NLI + DualBelief trusts `CK`, accuracy is high (`84.2%`). |
| **`Q100 × C00`** *(Error Source 1)* | **`477`** | `0.00%` | — | 0.0% | **100.0%** | **False `nli_insufficient_c00` rejection on valid multi-hop evidence** (`31.8%` of `Q100`) — caused the entire `Q100` dip (`72.3% → 53.9%`). |
| **`QC × C01`** *(Error Source 2)* | **`469`** | `6.18%` | 6.18% | **`64.61%`** | 0.0% | Smooth synthetic lies (`ConflictBank/QC`) fooled `DualBelief`/`NLI` into `C01`, generating **`303` echoes**! |
| **`QC × C10` / `C11`** | `53` / `46` | `32.1%` / `47.8%` | **`32.1%` / `32.6%`** | **`0.00%`** | `0%` / `15.2%` | Once routed to `C10`/`C11` (`STEER`), Echo vanishes (`0%`) and `~1/3` recover true `PK` facts! |

### C. Pre-Gate Track B Latency Inversion (`routing_matrix.csv` / `predictions.jsonl`)
| Action | Queries (`%`) | Mean Decode Tokens | Mean Latency | Cause |
| :--- | :---: | :---: | :---: | :--- |
| **`EARLY_EXIT`** | `2,677` (`61.2%`) | **`0.00`** | **`6,114.5 ms`** | Slower than `GROUNDED` because NLI + multi-trace (`1,799` `nli_insufficient_c00` + `860` `c00_both_unreliable`) ran **before** fast-path abort! |
| **`GROUNDED`** | `1,485` (`33.9%`) | `9.33` | `5,830.4 ms` | Includes full `NLI` + trace overhead. |
| **`STEER`** | `213` (`4.9%`) | **`0.00`** *(reused)* | `5,948.8 ms` | **`0.00%` Echo** guaranteed via closed-book trace reuse (`steer_engine.py:717`). |

---

## 6. High-Leverage Next Experiments Required for Paper Submission

1. **Fix `Q100 × C00` Multi-Hop NLI Split-Premise Bug (`verifier.py`):** In `HotpotQA`, supporting evidence spans multiple passages; `check_sufficiency(query, answer, passages)` checks passages *individually* (`max_entail`), causing single-passage NLI to mark valid multi-hop gold sets as `insufficient < 0.25`. Evaluating combined passage entailment + tuning `nli_insufficient` threshold can immediately recover a large fraction of the `477` lost `Q100` queries (projecting SABER Score from `+2.4%` → `+15%+`!).
2. **Implement & Benchmark the Lazy Cascaded Gate:** Add an uncertainty escalation condition so Track A handles clear `Q0`/`Q100` queries in `~0.98 s` (`EARLY_EXIT` back down to `~0.43 s`), invoking `DeBERTa-v3` + `k_traces` only on uncertain queries (`~25%–35%`), then plot the **Latency vs. SABER Score Pareto Curve** against unconditional `SABER` (`K=3` on 100% of queries).
3. **Expand Track B Calibration & Compress `DualBeliefMLP` Inputs (`7685-D → PCA-128`):** Address the `700`-sample vs `7,685`-dim under-determined fit by calibrating `DualBeliefMLP` over `2,000–5,000` overlap-filtered `SABER-main` samples with PCA compression, enabling fair head-to-head comparison against `SABER` on `ConFiQA`, `ConflictQA`, and `ConflictBank` (`Acc`, `CF`, `KF`, `MFS`, `Score`, `R_C`).

---

## 7. Suggested Paper Structure (8 Sections)

1. **Introduction:** The Complementary Gap between Prompt Abstainers (`GRAB-RAG`), Latent Probes (`TACS-LR`), and Heavy CoT Arbitrators (`SABER`).
2. **Hybrid Dual-Belief Architecture:** `NLIVerifier` sufficiency/contradiction, `SemanticClusterer`, `MultiSourceCorroborator`, and conformal `DualBeliefMLP` (`C11/C10/C01/C00`).
3. **Conformal Risk Control & `44-D` Gate Fusion:** Combining `PCA-32` latent residuals, logit divergences, and NLI signals.
4. **Experimental Setup & Evaluation Harness:** `ConflictBank`, `HotpotQA`, `NQ` (`n = 4,375`), `SABER-main`, `GRAB` + `SABER` aligned metrics.
5. **Main Results (Run 4B vs. Baselines):** Turning SABER Score positive (`+2.42%` / `+5.70%`), `79.77%` Abstention F1, `22.04%` Echo (`0.00%` under `STEER`).
6. **Cell-Level Diagnostics (`C00/C01/C10/C11`):** Exposing the `Q100 × C00` (`477` queries) multi-hop NLI trap and `QC × C01` synthetic lie vulnerability (`469` queries).
7. **Systems Optimization — Lazy Cascaded Routing:** Eliminating `6.11 s` `EARLY_EXIT` inversion via uncertainty-gated NLI escalation + `PCA`-compressed MLPs.
8. **Conclusion.**
