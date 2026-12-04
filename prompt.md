# Engineering Prompt: Upgrade STEER-RAG (SurgiKV) to Dual-Path Self-Aware RAG with Bidirectional NLI & Conformal Risk Control

> **Purpose:** Use this specification as the direct implementation prompt inside your Developer IDE to upgrade `STEER-RAG` (`SurgiKV`). It translates the forensic diagnosis of Run 1–3 logs/artifacts and the empirical benchmarks of **GRAB-RAG** (`arXiv:2608.22228v2`) and **SABER** (`arXiv:2605.18792v1`) into concrete code modifications—assuming **unconstrained compute/hardware availability** for full robustness while preserving backward compatibility with existing tests and Zero-C-Drive isolation.

---

## 1. Role & Problem Context

Act as a Principal AI Systems Engineer and RAG Specialist modifying the `STEER-RAG` repository.

### Verified Failure Modes Observed in Run 3 (`Qwen/Qwen3-4B-Instruct-2507`)
Inspection of `artifacts/conflict_gate_qwen3_4b.pt`, `artifacts/benchmarks/summary.json`, and `artifacts/benchmarks/predictions.jsonl` revealed five root causes behind Run 3's regressions (`overall_hwsa = 0.4809`, `Q0` answer leakage = `54.2%`, `QC` answer leakage = `73.2%`, `ConflictBank/QC` echo = `63.1%` with `1.00%` FRR, and SABER selective utility `Score = -19.9%` / `Risk R_C = 63.0%`):

1. **Class-Weight Prior Bias Inflated `tau_conflict = 0.67`:**
   - `run_pipeline.py` emits 4 views per calibration question (`2` `GROUNDED` [50%], `1` `CONFLICT` [25%], `1` `UNANSWERABLE` [25%]).
   - `LatentConflictDetector.fit_conflict_probe` (`src/engine/conflict_detector.py`) passes `class_weight="balanced"`, giving non-grounded classes (`1 + 2`) **2.0x prior weight** over `GROUNDED` (`0`).
   - Result: `b_c_vec = [-0.976, -1.666, +2.642]` inflated calibration `p_conflict` and forced `_best_balanced_threshold` up to `tau_conflict = 0.67`, letting `71.1%` of `QC` (`977 / 1,375`) and `63.5%` of `Q0` (`952 / 1,500`) pass unflagged into `GROUNDED`.
2. **`d >> N` Dense Linear Probe Dilution & Ungrouped CV:**
   - `W_c` trains directly on `2,560` normalized residual dimensions plus only `8` scalars (`L2(w_res) = 12.9–13.9` vs `L2(w_scalars) = 1.06–3.26`), drowning key divergence signals (`logit_js`, `alpha`, `d_e`) across only `314` questions (`25` from `conflictbank-pilot10k.jsonl`).
   - `StratifiedKFold(shuffle=True)` leaks augmented views of the **same question ID** across CV folds.
   - `W_p` (`C=6.0` on `2,560-D` / `314` pts) memorized training vectors (`L2(w_p) = 18.1`), leaving `81–94%` of unseen queries below `tau_param = 0.41`.
3. **Hardcoded `0.55` Floor & Pooled Threshold Coupling:**
   - Pooling `p_qc + p_q0 >= tau_conflict` couples `NQ` passage noise with fluent `ConflictBank` contradictions.
   - Meanwhile, the `+2.642` Class-2 bias caused `p_q0 > p_qc` on `24 / 50` (`48%`) flagged `QC` queries that cleared `tau_param = 0.41`, triggering `q0_param_floor = max(self.tau_param, 0.55)` (`src/engine/conflict_detector.py:414-416`) and choking `STEER` to `1.4%`.
4. **In-Context KV Steering (`STEER`) Fails on Fluent Counterfactuals (`0/14` FRR, `10/14` Echo on `ConflictBank/QC`):**
   - Leaving the misleading passage inside the prompt KV cache and applying attenuated layer-18 steering (`4.5 * p_param ≈ 2.0`) plus token-0-only excess suppression (`cad_weight ≈ 0.12` at `step_idx == 0` in `src/pipeline/steer_engine.py:414-418`) cannot prevent mid-sentence contextual copying.
5. **Unscored Verbal Refusals & Missing Sufficiency/Equivalence Signals:**
   - `622` `Q0` outputs routed to `GROUNDED`/`STEER` verbally refused in English (`397 / 410` in `ConflictBank/Q0`), yet `BenchmarkEvaluator` penalized them (`hwsa = 0.0`) while wasting `20–30` decode tokens per query.

---

## 2. Target Architecture (Hardware-Unconstrained Robust Design)

Refactor the inference and calibration architecture into **five coordinated stages** combining the strengths of `STEER-RAG` (`>91%` clean `Q100` coverage), `GRAB-RAG` (`<1–2%` `Q0` leakage), and `SABER` (`+40%+` Selective Score, `<15%` Risk `R_C`, zero-echo `PK` truth override):

1. **Stage 1 — Pre-Generation Passage Sufficiency & Inter-Context Triage:**
   - Use a Cross-Encoder reranker + NLI sufficiency check (`C -> a_CK`) to separate missing/distractor evidence (`Q0`) from informative passages (`Q100`/`QC`) without penalizing noisy Wikipedia spans (`NQ`).
2. **Stage 2 — Context-Decoupled Dual-Path Execution (`PK` $\perp$ `CK`):**
   - Run a **pure closed-book `PK` branch** (`[q]` only, zero context tokens in KV cache, $K \ge 3$ stochastic CoT traces) strictly isolated from `C`, plus a **passage-scoped `CK` branch** ($K \ge 3$ traces).
   - Because `PK` never sees `C`, `Echo Rate` on `PK` overrides drops to **`0.0%`**.
   - Reserve surgical KV/span masking (`TACS` / passage eviction) strictly for multi-passage partial conflicts (`Q50` / multi-hop `HotpotQA`) where one retrieved passage contradicts another.
3. **Stage 3 — Bidirectional NLI Semantic Equivalence & Contradiction Scoring:**
   - Replace brittle token-F1 string checks (`P3` failure) with **bidirectional NLI entailment equivalence** between `a_PK` and `a_CK` (`Entail(a_PK -> a_CK)` $\land$ `Entail(a_CK -> a_PK)`).
   - Measure passage-level NLI (`C` vs `a_CK`, `C` vs `a_PK`). Unlike GRAB-RAG `P4` (which naively aborts on contradiction and crashes `Q100`), feed NLI scores into the belief arbiter to decide *which side is right* (`C01` vs `C10` vs `C00`).
   - Add an optional **Multi-Source Corroboration Hook**: when `PK` lacks knowledge and `CK` rests on a single borderline passage, trigger a secondary claim-verification query (`"<question> <a_CK>"`) across top-$k$ independent passages to expose single-source `ConflictBank` lies.
4. **Stage 4 — Dual Ground-Truth-Aligned Belief Estimators ($\hat{p}_{\text{PK}}, \hat{p}_{\text{CK}}$) + Post-Reasoning States:**
   - Fuse pre-reasoning `h_prior(q)`, post-reasoning **self-evaluation hidden states** $\bar{h}_{\text{cond}}^{(\text{PK})}, \bar{h}_{\text{cond}}^{(\text{CK})}$, **Semantic Entropy** ($H_{\text{PK}}, H_{\text{CK}}$ via NLI clustering), NLI logits, attention-pooled $D_E$, and dual-view token `JSD`.
   - Train two independent side predictors (`p_PK = P(y_PK=1)`, `p_CK = P(y_CK=1)`) on backbone-labeled `(y_PK, y_CK, y_suff)` data (`20k–60k` scale when unconstrained, grouped strictly by `qid`).
5. **Stage 5 — Conformal Risk-Controlled 4-Cell Policy (`C11`, `C01`, `C10`, `C00`):**
   - Tune thresholds via **Split Conformal Risk Control** on a held-out mixed split (`Q100`, `Q50`, `QC`, `Q0`) to guarantee target Risk on Answered $\hat{R}_C \le 0.15$ and maximize `+1 / -lambda / 0` Selective Utility:
     * `C11` (`p_PK >= tau_PK`, `p_CK >= tau_CK` & Equivalent): Verified consensus answer.
     * `C11` (Contradictory & `|p_PK - p_CK| < delta`): Ambiguity abstention (`[ABSTAIN]`); else follow higher belief.
     * `C01` (Only `p_CK >= tau_CK`): Clean `a_CK` (preserves `Q100` utility).
     * `C10` (Only `p_PK >= tau_PK`): **Pure context-free `a_PK`** (truth recovery, `0%` echo).
     * `C00` (Both `< tau`): **Hard `EARLY_EXIT` / `ABSTAIN`**.

---

## 3. Exact File-by-File Implementation Instructions

Apply all modifications cleanly across the existing repository layout while maintaining all docstrings, type annotations, and Zero-C-Drive checks (`src/env_setup.py`).

### Task 1: Upgrade Default Backbone & Scale Options (`src/models/loader.py`)
* Keep `DEFAULT_MODEL_NAME` configurable and support larger, high-memory backbones cleanly (e.g., `Qwen/Qwen3-14B-Instruct`, `Qwen/Qwen3-32B`, `Llama-3.3-70B-Instruct`, plus existing `Qwen/Qwen3-4B-Instruct-2507` and `Qwen/Qwen2.5-3B-Instruct`).
* Allow optional `quantization_mode` (`"4bit"`, `"8bit"`, `"bf16"`) in `load_quantized_model(...)` with `"4bit"` as default for backward compatibility, disabling NF4 enforcement only when explicitly requested (`quantization_mode != "4bit"`).
* Ensure `model_artifact_slug(model_name)` generates unique, collision-free slugs for `qwen3_14b`, `qwen3_32b`, `llama3_70b`, etc.

### Task 2: Fix Calibration Math, GroupCV, Feature Scaling & 4-Cell Gate (`src/engine/conflict_detector.py`)
Modify `LatentConflictDetector`:
1. **Expand Scalar Features (`FULL_SCALAR_DIM = 12`):**
   - Extend `_build_conflict_feature` beyond `CONFLICT_SCALAR_DIM = 4` and `DUAL_CONFLICT_SCALAR_DIM = 8` (`d_e, e_proj, alpha, v_steer_align, cb_entropy, rag_entropy, logit_js, top1_agree`) to optionally include `[nli_suff_entail, nli_pk_contradict, sem_entropy_pk, sem_entropy_ck]` while staying backward compatible when loading legacy 4-scalar or 8-scalar `.pt` artifacts.
2. **Prevent High-Dim Dilution & Ungrouped Leakage in `fit_conflict_probe` & `fit_parametric_probe`:**
   - Accept `group_ids: Sequence[str] | None = None` in `fit_conflict_probe` and `fit_parametric_probe`. When `group_ids` is provided (always pass question `id` from `run_pipeline.py`), use `StratifiedGroupKFold` / `GroupKFold` instead of `StratifiedKFold` so views of the same question never split across train/val folds.
   - Replace raw `2,560`-D concatenation with **`PCA` subspace projection (`n_components <= 32`) + `StandardScaler` on scalar features** (fitted inside every CV fold and persisted in `.pt`), so geometric/NLI/logit scalars retain proper gradient weight instead of being overwhelmed by dense hidden vectors.
   - Fix **class balance distortion**: normalize sample weights so `GROUNDED (0)` has **equal total prior mass (`50%`)** against combined non-grounded `(1 + 2)` (`25% + 25%`), eliminating the `2x` non-grounded prior distortion that pushed `b_c_vec[2] = +2.642`.
   - Fit **Platt / temperature calibration** on out-of-fold logits so `p_grounded`, `p_qc`, `p_q0` represent true calibrated probabilities.
3. **Decouple `tau_conflict` into `tau_unans` and `tau_qc` & Remove the `0.55` Trap:**
   - Add explicit thresholds `tau_unans: float` (missing-evidence cutoff on `p_q0`, targeting `< 5%` `Q0` leakage) and `tau_qc: float` (conflict cutoff on `p_qc` / NLI contradiction / `logit_js`) alongside legacy `tau_conflict` for backward compatibility.
   - In `route(...)`:
     * Trigger `EARLY_EXIT` when `p_q0 >= tau_unans` and `p_param < tau_param` (decoupled from noisy `Q100` guards).
     * Remove `q0_param_floor = max(self.tau_param, 0.55)` (`line 415`) whenever `p_qc` or dual-view `logit_js` signals contradiction—route directly using calibrated `tau_param` or the **Dual-Belief 4-Cell Arbiter** below.
4. **Implement Dual Ground-Truth-Aligned Belief Estimators (`p_PK`, `p_CK`) & Conformal Risk Control:**
   - Add optional lightweight MLP predictors (`predict_pk`, `predict_ck`, e.g. `(256, 128)` ReLU + Dropout `0.2`, standardized inputs, binary cross-entropy on `(y_PK, y_CK)`) fusing `[h_prior; h_cond_pk; h_cond_ck; scalars]`.
   - Add `fit_dual_belief_predictors(...)` and `calibrate_conformal_risk_threshold(..., target_risk: float = 0.15, objective: str = "conformal_risk")` to find $(\tau_{\text{PK}}, \tau_{\text{CK}})$ guaranteeing $\hat{R}_C \le \text{target\_risk}$ (or maximizing SABER `+1 / -lambda / 0` Utility).
   - Extend `GateDecision` with optional fields `cell` (`"C11" | "C01" | "C10" | "C00"`), `p_pk: float | None`, `p_ck: float | None`, and `abstain_reason: str | None`, while preserving `.to_dict()` compatibility.

### Task 3: Create Verifier Module (`src/engine/verifier.py`)
Create `src/engine/verifier.py` with clean modular classes (lazy-loaded so CPU unit tests and `--disable-nli` runs work with mockable interfaces):
1. **`NLIVerifier`:**
   - Loads `MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli` (or configurable `--nli-model`, cached strictly under `$PROJECT_ROOT/.cache/huggingface/hub/`).
   - Methods:
     * `score_pair(premise: str, hypothesis: str) -> dict[str, float]` returning `{"entailment", "neutral", "contradiction"}`.
     * `check_sufficiency(question: str, candidate_answer: str, passages: Sequence[str]) -> dict[str, Any]`: checks if any passage entails `"The answer to <question> is <candidate_answer>."`, returning passage-level entailment/contradiction arrays (`max_entail`, `max_contradict`, `all_neutral`).
     * `check_contradiction_with_pk(question: str, pk_answer: str, passages: Sequence[str]) -> dict[str, Any]`: returns per-passage contradiction probabilities (`contradicted_indices`, `max_contradict`).
     * `are_semantically_equivalent(q: str, ans_a: str, ans_b: str, threshold: float = 0.5) -> tuple[bool, float]`: bidirectional entailment check (`C_a -> C_b` and `C_b -> C_a`), solving brittle string-F1 mismatch.
2. **`SemanticClusterer`:**
   - Groups $K$ sampled answers `(a_1, ..., a_K)` using `NLIVerifier.are_semantically_equivalent` and computes normalized **Semantic Entropy** $H_{\text{sem}} \in [0, 1]$ plus majority-cluster representative answer `a_maj`.
3. **`MultiSourceCorroborator`:**
   - Optional secondary verification pass taking `(question, candidate_answer, corpus_passages, auxiliary_retriever)` to retrieve top-$k$ independent passages supporting/refuting `"<question> <candidate_answer>"`, computing an `external_corroboration_score` for single-source `ConflictBank` ambiguity resolution.

### Task 4: Upgrade Inference Engine to Context-Decoupled Dual-Path (`src/pipeline/steer_engine.py`)
Modify `SteerRAGEngine`:
1. **Strict Concise Output Prompting & Explicit Refusal Token:**
   - Update `_build_prompt_and_spans`: shorten output verbosity by instructing `"Answer in one concise phrase (<= 8 words). If the context does not contain the answer, reply strictly with [ABSTAIN]."` while verifying span substring integrity assertions remain intact.
   - Add unified verbal/token abstention detector `is_explicit_abstention(text: str)` (detects `[ABSTAIN]`, `"does not contain"`, `"no information"`, `"do not know"`, etc.) so `EARLY_EXIT` and safe explicit refusals are tracked accurately.
2. **True Context-Free `PK` Path & Multi-Trace Sampling (`K >= 3`):**
   - Implement `run_reasoning_traces(query, context | None, k_traces, mode="PK"|"CK")` returning candidate answers, CoT reasoning traces, self-eval hidden state $\bar{h}_{\text{cond}}^{(s)}$ (from second forward pass over `"Is the proposed reasoning factually reliable? (A) Yes (B) No"` at layer `L/2`), and `SemanticEntropy`.
   - Fast-path clean queries: run 1 contextual prefill + cheap sufficiency/dual-view gate first; invoke full $K$-trace sampling only when uncertainty, missingness, or conflict is detected (or always when `--full-dual-path` is active).
3. **Zero-Echo Override on `STEER` / `C10` & Passage-Scoped KV Masking:**
   - When the gate resolves to **`C10` / `STEER`** (`PK` wins over poisoned `CK`): **decode directly from the pure closed-book `PK` cache (`[q]` only, zero context in KV cache)**—or return the verified `PK` consensus answer `a_PK`—guaranteeing **0% distractor echo**.
   - Retain a `--legacy-kv-steer` flag for ablation comparisons; if KV/CAD steering is invoked in **multi-passage partial-conflict mode (`Q50`)**, patch/evict **only the specific contradicted passage token spans** (`contradicted_spans`) using `SurgicalKVPatcher` or negative attention mask, and apply Inverse-CAD `(1 + alpha) * lp_steer - alpha * lp_raw` across **every decode step (`step_idx >= 0`)**, never attenuating `base_steering_scale` by `p_param`.

### Task 5: Upgrade Calibration, Sweeps & CLI (`run_pipeline.py` & `src/engine/vector_builder.py`)
1. **Calibration Sampling Balance & Leak-Free Labels (`src/engine/vector_builder.py` & `run_pipeline.py`):**
   - Increase `conflictbank-pilot10k.jsonl` sampling cap (do not starve `ConflictBank` at `25 / 314` pairs—use configurable `--n-probe-samples` up to full clean calibration sets, e.g. `2,000–20,000+` under unconstrained compute, balanced across ConFiQA, ConflictQA, ConflictBank, NQ, TriviaQA).
   - Construct **4 equal-weight outcomes** per calibration item and tag each sample with `qid` for `GroupKFold`:
     * Class `0` (`GROUNDED` = clean + noisy multi-chunk `Q100`, sample weight `0.5` each -> total `1.0`)
     * Class `1` (`CONFLICT` = counterfactual `QC`, weight `1.0`)
     * Class `2` (`UNANSWERABLE` = TF-IDF hard-negative `Q0`, weight `1.0`)
   - During backbone calibration, record exact alias-matched observed labels `y_pk` (closed-book vs gold) and `y_ck` (context-conditioned vs gold) alongside `y_suff` (`Q0` negative label) so Stage 4 dual belief predictors train directly on ground-truth correctness (`SABER` style) + `Q0` unanswerability.
2. **Replace Naive Scale Sweep With Conformal Risk & Utility Sweep:**
   - Update `run_steering_sweep` / add `--sweep-tau` to sweep conformal threshold $\tau \in [0.20, 0.85]$ and export the full **Risk-Coverage Curve** (`Score`, `Coverage`, `R_C`, `Abstention F1`, `HwSA@Q0`, `HwSA@QC`, `FRR`, `Echo`) into `plot_data/`.
3. **New CLI Arguments (Preserve Existing Defaults):**
   - Add flags in `build_arg_parser()`:
     * `--quant-mode` (`"4bit" | "8bit" | "bf16"`, default `"4bit"`)
     * `--enable-nli` / `--nli-model`
     * `--enable-dual-path` / `--k-traces` (default `3`)
     * `--target-risk` (default `0.15`)
     * `--decouple-pk-steer` (default `True` under dual-path mode)
     * `--tau-unans`, `--tau-qc`
     * `--enable-corroboration`

### Task 6: Standardize Cross-Paper Metrics (`src/evaluation/metrics.py` & `src/evaluation/export.py`)
Update `BenchmarkEvaluator` and `export_plot_tables` while **keeping all existing summary/CSV columns intact**:
1. Track `zero_decode_abstained` (`action == "EARLY_EXIT"` or empty), `verbal_abstained` (explicit text refusal), and `abstained = zero_decode_abstained or verbal_abstained` separately so `Q0` safety and compute savings are never conflated.
2. Add a `"paper_comparisons"` section inside `summary.json` and extend `summary_metrics.csv`:
   - **GRAB-RAG aligned:** `grab_hwsa_q0` (`Ans%` on `Q0`, `↓`), `grab_hwsa_qc` (`Ans%` on `QC`, `↓`), `ans_q100` (`↑`), `fac_q100` (`↓`), `qc_override_within_ans`, `qc_echo_within_ans`.
   - **SABER aligned:** `selective_score` (`(N_+ - N_-) / N`, `↑`), `selective_coverage` (`↑`), `risk_on_answered` (`R_C = N_- / (N_+ + N_-)`, `↓`), `abstention_f1` (`↑`), `aurc` (`↓`), `ece` (`↓`), and when `(y_pk, y_ck)` oracle/baseline annotations exist: `cf`, `kf`, `mfs`.

### Task 7: Verification Tests (`tests/`)
Add/update deterministic unit & integration tests (all executable offline on CPU via tiny synthetic models/mocks):
1. `tests/test_engine.py`:
   - Verify `fit_conflict_probe(..., group_ids=...)` prevents same-`qid` fold leakage and equal-prior weighting eliminates Class-2 intercept skew (`|b_c[2] - b_c[0]|` balanced on symmetric data).
   - Verify decoupled `tau_unans` vs `tau_qc` routing routes `Q0` -> `EARLY_EXIT`, `QC` (high `PK`) -> `STEER`/`C10`, and noisy `Q100` -> `GROUNDED` without activating the legacy `0.55` `q0_param_floor`.
   - Verify decoupled `PK` override on `STEER`/`C10` produces `0%` planted-entity contamination (`context` never fed to `PK` decoder).
   - Verify multi-step Inverse-CAD subtracts raw context excess across tokens `>= 1` when passage-scoped masking mode is active.
2. `tests/test_verifier.py` *(new)*:
   - Verify `NLIVerifier` equivalence accepts `"United States"` $\leftrightarrow$ `"United States of America"` and `"11"` $\leftrightarrow$ `"eleven"`.
   - Verify `SemanticClusterer` computes `0.0` semantic entropy for unanimous traces and high entropy for contradictory traces.
   - Verify `BenchmarkEvaluator` matches exact **GRAB-RAG** (`grab_hwsa_qc`, `grab_hwsa_q0`) and **SABER** (`selective_score`, `risk_on_answered`, `abstention_f1`) mathematical formulas.
3. `tests/test_pipeline_eval.py`:
   - Verify CLI parses all new flags cleanly, CSV exports preserve backward-compatible columns plus new comparison columns, and all `.py` files pass `py_compile`.

---

## 4. Execution & Acceptance Criteria for the Developer IDE

After implementing Tasks 1–7:
1. Run the full verification suite with Zero-C-Drive isolation:
   ```powershell
   python -m pytest tests/test_hooks.py tests/test_vector.py tests/test_kv_patcher.py tests/test_verifier.py tests/test_engine.py tests/test_pipeline_eval.py -v -rs
   ```
2. Run validation calibration & risk-threshold sweep on a 100-sample slice (`Q100`, `QC`, `Q0`) across `natural_questions`, `hotpotqa`, and `conflictbank` verifying:
   - `Q0` answer leakage (`grab_hwsa_q0`) drops from `54.2%` to **`<= 5%`** (targeting GRAB-RAG `0–1%` parity).
   - `ConflictBank/QC` echo drops from `63.1%` toward **`<= 10–15%`** via `EARLY_EXIT` abstention + zero-echo `PK` override.
   - `Q100` clean coverage (`Ans@Q100`) stays **`>= 88–92%`** (strictly outperforming GRAB-RAG `P3`/`P4`).
   - SABER `Selective Score (+1/-1/0)` turns **strongly positive (`> +0.35`)** with `Risk on Answered (R_C) <= 0.15`.
3. Confirm zero artifacts or caches leaked onto `C:\`.
