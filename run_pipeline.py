"""Master STEER-RAG (SurgiKV) Orchestrator, Conformal Risk Sweeper & Benchmark Runner.

Executes offline calibration (SVD steering vector + grouped-CV ``W_p`` and PCA-compressed
3-class ``W_c`` with equal grounded prior weighting & Platt scaling, plus optional Dual-Belief
MLPs + Split Conformal Risk Control), optionally sweeps steering scales or conformal
thresholds, evaluates Natural Questions, HotpotQA, and ConflictBank across Q100, QC,
and Q0, and exports STEER-RAG, GRAB-RAG, and SABER comparison metrics & plot CSV tables.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Sequence

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.env_setup import assert_zero_c_drive_env, configure_usb_environment

configure_usb_environment(PROJECT_ROOT)

import numpy as np
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from tqdm import tqdm

from src.engine.conflict_detector import (
    LatentConflictDetector,
    default_detector_path_for_model,
)
from src.engine.kv_patcher import SurgicalKVPatcher
from src.engine.vector_builder import (
    SVDSteeringVectorBuilder,
    default_vector_path_for_model,
    load_contrastive_pairs,
    load_steering_vector,
)
from src.engine.verifier import (
    DEFAULT_NLI_MODEL,
    MultiSourceCorroborator,
    NLIVerifier,
)
from src.evaluation.export import (
    export_paper_comparison_table,
    export_plot_tables,
    export_sweep_table,
    export_tau_risk_coverage_table,
)
from src.evaluation.metrics import BenchmarkEvaluator, contains_answer
from src.evaluation.regimes import CorpusRegimeBuilder, load_eval_records
from src.models.hooks import LatentHookManager, resolve_decoder_layers
from src.models.loader import DEFAULT_MODEL_NAME, get_vram_usage_gb, load_quantized_model
from src.pipeline.steer_engine import (
    SteerRAGEngine,
    compute_dual_view_logit_metrics,
    split_numbered_passages,
)

ALL_DATASETS = ("natural_questions", "hotpotqa", "conflictbank")
ALL_REGIMES = ("Q100", "QC", "Q0")


@torch.no_grad()
def _greedy_short_answer(
    model: torch.nn.Module,
    tokenizer: Any,
    prompt: str,
    *,
    max_new_tokens: int = 16,
    max_input_tokens: int = 1024,
) -> str:
    device = next(model.parameters()).device
    enc = tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True,
        max_length=max_input_tokens,
    ).to(device)
    out_ids = model.generate(
        **enc,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        pad_token_id=tokenizer.pad_token_id,
    )
    prompt_len = int(enc["input_ids"].shape[1])
    return tokenizer.decode(out_ids[0, prompt_len:], skip_special_tokens=True).strip()


def _pick_calibration_hard_negative(
    idx: int,
    pairs: Sequence[dict[str, str]],
    tfidf_matrix: Any,
    vectorizer: TfidfVectorizer,
    gold_ans: Sequence[str],
) -> str:
    """Pick a topically overlapping distractor passage without gold answer leakage."""
    n_pairs = len(pairs)
    q_vec = vectorizer.transform([pairs[idx]["question"]])
    scores = (tfidf_matrix @ q_vec.T).toarray().ravel()
    ranked = np.argsort(-scores)
    for cand_idx in ranked:
        c_i = int(cand_idx)
        if c_i == idx or pairs[c_i].get("group_id") == pairs[idx].get("group_id"):
            continue
        cand_ctx = pairs[c_i]["gold_context"]
        if not gold_ans or not contains_answer(cand_ctx, gold_ans):
            return cand_ctx
    return pairs[(idx + max(1, n_pairs // 2)) % n_pairs]["gold_context"]


def _extract_probe_sample(
    *,
    helper_engine: SteerRAGEngine,
    model: torch.nn.Module,
    tokenizer: Any,
    hook_mgr: LatentHookManager,
    detector: LatentConflictDetector,
    v_unit: torch.Tensor,
    device: torch.device,
    question: str,
    context: str,
    cb_logits_0: torch.Tensor,
    verifier: NLIVerifier | None = None,
    cb_ans: str = "",
) -> dict[str, Any] | None:
    """Run prefill pass and extract attention-pooled, dual-view, & optional NLI features."""
    p_str, c_char, q_char = helper_engine._build_prompt_and_spans(question, context)
    enc, c_tok, q_tok = helper_engine._tokenize_with_spans(p_str, c_char, q_char)
    seq_len = int(enc["input_ids"].shape[1])
    if seq_len <= 1:
        return None

    hook_mgr.reset()
    hook_mgr.track_attention = True
    hook_mgr.set_token_spans(context_span=c_tok, query_span=q_tok)
    rag_out = model(
        input_ids=enc["input_ids"].to(device),
        attention_mask=enc["attention_mask"].to(device),
        use_cache=False,
    )
    h_q_rag, h_ctx_rag = hook_mgr.get_states(
        query_pos=q_tok[1] - 1,
        context_pos=seq_len - 1,
        query_span=q_tok,
        context_span=c_tok,
        pool_context_with_attention=True,
    )
    alpha = hook_mgr.attn_attribution.get("alpha")
    d_e, e_proj = detector.compute_dissonance(h_q_rag, h_ctx_rag)
    c_unit = h_ctx_rag / (torch.linalg.norm(h_ctx_rag) + 1e-12)
    v_align = float(torch.dot(c_unit, v_unit).item())
    dual = compute_dual_view_logit_metrics(cb_logits_0, rag_out.logits[:, -1, :].detach())

    nli_suff_entail = None
    nli_pk_contradict = None
    ck_ans = ""
    if verifier is not None:
        ck_ans = _greedy_short_answer(model, tokenizer, p_str)
        passages = split_numbered_passages(context)
        suff = verifier.check_sufficiency(question, ck_ans, passages)
        nli_suff_entail = float(suff["max_entail"])
        if cb_ans:
            pk_chk = verifier.check_contradiction_with_pk(question, cb_ans, passages)
            nli_pk_contradict = float(pk_chk["max_contradict"])

    return {
        "h_q": h_q_rag,
        "h_ctx": h_ctx_rag,
        "d_e": d_e,
        "e_proj": e_proj,
        "alpha": alpha,
        "v_steer_align": v_align,
        "cb_entropy": dual["cb_entropy"],
        "rag_entropy": dual["rag_entropy"],
        "logit_js": dual["logit_js"],
        "top1_agree": dual["top1_agree"],
        "nli_suff_entail": nli_suff_entail,
        "nli_pk_contradict": nli_pk_contradict,
        "ck_ans": ck_ans,
    }


@torch.no_grad()
def calibrate_conflict_detector(
    model: torch.nn.Module,
    tokenizer: Any,
    v_steer: torch.Tensor,
    *,
    num_samples: int = 320,
    early_layer: int,
    mid_layer: int,
    steering_scale: float,
    tau_param: float | None,
    tau_alpha: float,
    pca_dim: int = 32,
    verifier: NLIVerifier | None = None,
    fit_dual_beliefs: bool = False,
    k_traces: int = 3,
    target_risk: float = 0.15,
    concise_prompt: bool = True,
    output_path: Path,
) -> LatentConflictDetector:
    """Calibrate grouped-CV ``W_p``, PCA+scaled 3-class ``W_c``, & optional Dual-Belief MLPs."""
    pairs = load_contrastive_pairs(
        max_pairs=num_samples,
        include_all_conflicts_per_item=True,
    )
    hidden_dim = int(model.config.hidden_size)
    detector = LatentConflictDetector(
        hidden_dim=hidden_dim,
        tau_param=0.5 if tau_param is None else tau_param,
        tau_alpha=tau_alpha,
        base_steering_scale=steering_scale,
    )
    device = next(model.parameters()).device
    v_unit = v_steer.detach().float().cpu()
    v_unit = v_unit / (torch.linalg.norm(v_unit) + 1e-12)

    helper_engine = SteerRAGEngine(
        model=model,
        tokenizer=tokenizer,
        detector=detector,
        patcher=SurgicalKVPatcher.from_model(model, target_layer=mid_layer, steering_scale=steering_scale),
        v_steer=v_unit,
        early_layer=early_layer,
        mid_layer=mid_layer,
        verifier=verifier,
        k_traces=k_traces,
        concise_prompt=concise_prompt,
    )

    vectorizer = TfidfVectorizer(max_features=10000, stop_words="english")
    tfidf_matrix = vectorizer.fit_transform([p["gold_context"] for p in pairs])

    hook_mgr = LatentHookManager(
        model,
        early_layer=early_layer,
        mid_layer=mid_layer,
        capture_on_cpu=True,
        track_attention=True,
    )

    h_q_samples: list[torch.Tensor] = []
    pk_labels: list[int] = []
    h_q_groups: list[str] = []
    seen_wp_groups: set[str] = set()

    conflict_samples: list[dict[str, Any]] = []
    conflict_labels: list[int] = []
    conflict_groups: list[str] = []
    grounded_d_e: list[float] = []
    dissonant_d_e: list[float] = []

    dual_feat_rows: list[torch.Tensor] = []
    dual_y_pk: list[int] = []
    dual_y_ck: list[int] = []
    dual_groups: list[str] = []

    try:
        for idx, pair in enumerate(tqdm(pairs, desc="Calibrating grouped W_p & 3-class W_c")):
            question = pair["question"]
            gid = str(pair.get("group_id") or pair["id"])
            gold_ans = [pair["ground_truth"]] if pair["ground_truth"] else []

            cb_prompt, _, _ = helper_engine._build_prompt_and_spans(question, "")
            h_q_cb, cb_logits_0, _ = helper_engine.extract_closed_book_state(question, hook_mgr=hook_mgr)
            cb_ans = _greedy_short_answer(model, tokenizer, cb_prompt) if (gold_ans or verifier or fit_dual_beliefs) else ""
            y_pk = 1 if (gold_ans and contains_answer(cb_ans, gold_ans)) else 0

            if gold_ans and gid not in seen_wp_groups:
                seen_wp_groups.add(gid)
                h_q_samples.append(h_q_cb)
                pk_labels.append(y_pk)
                h_q_groups.append(gid)

            hard_neg_ctx = _pick_calibration_hard_negative(idx, pairs, tfidf_matrix, vectorizer, gold_ans)
            noisy_gold_ctx = (
                f"[1] {pair['gold_context']}\n\n[2] {hard_neg_ctx}"
                if (idx % 2 == 0)
                else f"[1] {hard_neg_ctx}\n\n[2] {pair['gold_context']}"
            )

            views = (
                (0, pair["gold_context"], True),
                (0, noisy_gold_ctx, True),
                (1, pair["misleading_context"], False),
                (2, hard_neg_ctx, False),
            )
            pk_trace = (
                helper_engine.extract_trace_and_self_eval(question, "", k_traces=k_traces)
                if fit_dual_beliefs
                else None
            )

            for cls_label, ctx_str, is_grounded in views:
                sample_dict = _extract_probe_sample(
                    helper_engine=helper_engine,
                    model=model,
                    tokenizer=tokenizer,
                    hook_mgr=hook_mgr,
                    detector=detector,
                    v_unit=v_unit,
                    device=device,
                    question=question,
                    context=ctx_str,
                    cb_logits_0=cb_logits_0,
                    verifier=verifier,
                    cb_ans=cb_ans,
                )
                if sample_dict is None:
                    continue
                conflict_samples.append(sample_dict)
                conflict_labels.append(cls_label)
                conflict_groups.append(gid)
                if is_grounded:
                    grounded_d_e.append(sample_dict["d_e"])
                else:
                    dissonant_d_e.append(sample_dict["d_e"])

                if fit_dual_beliefs and pk_trace is not None and gold_ans:
                    ck_trace = helper_engine.extract_trace_and_self_eval(question, ctx_str, k_traces=k_traces)
                    y_pk_tr = 1 if contains_answer(pk_trace["majority_answer"], gold_ans) else 0
                    y_ck_tr = 1 if (cls_label != 2 and contains_answer(ck_trace["majority_answer"], gold_ans)) else 0
                    h_p_n = h_q_cb / (torch.linalg.norm(h_q_cb) + 1e-12)
                    h_pk_n = pk_trace["h_cond"] / (torch.linalg.norm(pk_trace["h_cond"]) + 1e-12)
                    h_ck_n = ck_trace["h_cond"] / (torch.linalg.norm(ck_trace["h_cond"]) + 1e-12)
                    sc_t = torch.tensor(
                        [
                            float(sample_dict["d_e"]),
                            float(sample_dict["alpha"] if sample_dict["alpha"] is not None else 0.0),
                            float(sample_dict["logit_js"]),
                            float(pk_trace["semantic_entropy"]),
                            float(ck_trace["semantic_entropy"]),
                        ],
                        dtype=torch.float32,
                    )
                    dual_feat_rows.append(torch.cat([h_p_n, h_pk_n, h_ck_n, sc_t], dim=0))
                    dual_y_pk.append(y_pk_tr)
                    dual_y_ck.append(y_ck_tr)
                    dual_groups.append(gid)
    finally:
        hook_mgr.remove()

    if len(set(pk_labels)) >= 2 and len(pk_labels) >= 8:
        probe_stats = detector.fit_parametric_probe(
            h_q_samples,
            pk_labels,
            group_ids=h_q_groups,
            tune_threshold=(tau_param is None),
        )
        if tau_param is not None:
            detector.tau_param = float(tau_param)
        print(
            f"[Calib] Grouped W_p probe: train_acc={probe_stats['train_accuracy']:.3f}, "
            f"oof_acc={probe_stats['oof_accuracy']:.3f}, tau_param={detector.tau_param:.3f} "
            f"(N={int(probe_stats['n_samples'])}, pk_pos={sum(pk_labels)})"
        )
    else:
        print(
            f"[Calib] Warning: single-class closed-book labels (pos={sum(pk_labels)}/{len(pk_labels)}); "
            "keeping uncalibrated W_p prior."
        )

    if len(set(conflict_labels)) >= 2 and len(conflict_samples) >= 16:
        conf_stats = detector.fit_conflict_probe(
            conflict_samples,
            conflict_labels,
            group_ids=conflict_groups,
            pca_dim=pca_dim,
            equal_grounded_prior=True,
            tune_temperature=True,
        )
        print(
            f"[Calib] PCA-{int(conf_stats['pca_dim'])} 3-class W_c (GroupCV): "
            f"oof_acc={conf_stats['oof_accuracy']:.3f}, bin_acc={conf_stats['binary_dissonance_acc']:.3f}, "
            f"tau_conflict={detector.tau_conflict:.3f}, tau_qc={detector.tau_qc:.3f}, "
            f"tau_unans={detector.tau_unans:.3f}, T={detector.conflict_temp:.2f} "
            f"(N={int(conf_stats['n_samples'])})"
        )

    if grounded_d_e and dissonant_d_e:
        tau_d = detector.calibrate_dissonance_threshold(grounded_d_e, dissonant_d_e)
        print(
            f"[Calib] Calibrated tau_dissonance={tau_d:.4f} (98th-pct guard; "
            f"mean_grounded={sum(grounded_d_e)/len(grounded_d_e):.4f}, "
            f"mean_dissonant={sum(dissonant_d_e)/len(dissonant_d_e):.4f})"
        )

    if fit_dual_beliefs and len(dual_feat_rows) >= 16:
        with torch.enable_grad():
            db_stats = detector.fit_dual_belief_predictors(
                dual_feat_rows,
                dual_y_pk,
                dual_y_ck,
                group_ids=dual_groups,
            )
        p_pks, p_cks = [], []
        for feat in dual_feat_rows:
            pp, pc = detector.predict_dual_beliefs(feat)
            p_pks.append(pp)
            p_cks.append(pc)
        conf_res = detector.calibrate_conformal_risk_threshold(
            p_pks,
            p_cks,
            dual_y_pk,
            dual_y_ck,
            target_risk=target_risk,
            objective="conformal_risk",
        )
        print(
            f"[Calib] Dual-Belief MLPs (dim={int(db_stats['dual_input_dim'])}): "
            f"pk_val={db_stats['pk_val_score']:.3f}, ck_val={db_stats['ck_val_score']:.3f} | "
            f"Conformal tau={conf_res['tau']:.2f} (risk={conf_res['conformal_risk']:.3f}, cov={conf_res['coverage']:.3f})"
        )

    detector.save(output_path)
    return detector


def _prepare_eval_items(
    datasets: Sequence[str],
    regimes: Sequence[str],
    *,
    max_samples: int | None,
    seed: int,
) -> list[tuple[str, str, list[dict[str, Any]]]]:
    prepared: list[tuple[str, str, list[dict[str, Any]]]] = []
    for ds_name in datasets:
        records = load_eval_records(ds_name, max_samples=max_samples)
        regime_builder = CorpusRegimeBuilder(records, seed=seed)
        for regime in regimes:
            items = []
            for idx, rec in enumerate(records):
                built = regime_builder.build_item(rec, regime, idx_seed=idx)
                if built is not None:
                    items.append(built)
            prepared.append((ds_name, regime, items))
    return prepared


def run_steering_sweep(
    engine: SteerRAGEngine,
    prepared_items: Sequence[tuple[str, str, list[dict[str, Any]]]],
    scales: Sequence[float],
    *,
    max_new_tokens: int,
    output_path: Path,
) -> tuple[float, list[dict[str, Any]]]:
    """Sweep KV steering scales across prepared validation items and return best lambda."""
    sweep_rows: list[dict[str, Any]] = []
    best_scale = float(scales[0])
    best_score = -1.0

    for scale in scales:
        evaluator = BenchmarkEvaluator()
        for ds_name, regime, items in prepared_items:
            pbar = tqdm(items, desc=f"Sweep lambda={scale:.1f} | {ds_name}/{regime}", unit="q")
            for item in pbar:
                res = engine.generate(
                    query=item["question"],
                    context=item["context"],
                    max_new_tokens=max_new_tokens,
                    steering_scale_override=float(scale),
                    decouple_pk_steer_override=False,
                )
                dec = res["decision"]
                evaluator.add_result(
                    dataset=ds_name,
                    regime=regime,
                    qid=item["id"],
                    prediction=res["answer"],
                    gold_answers=item["answers"],
                    action=res["action"],
                    decode_tokens=res["decode_tokens"],
                    max_new_tokens=max_new_tokens,
                    latency_ms=res["latency_ms"],
                    planted_answer=item["planted_answer"],
                    d_e=dec["d_e"],
                    p_param=dec["p_param"],
                    p_conflict=dec.get("p_conflict"),
                    alpha=dec.get("alpha"),
                    steering_scale=float(scale) if res["action"] == "STEER" else 0.0,
                    cell=dec.get("cell"),
                    p_pk=dec.get("p_pk"),
                    p_ck=dec.get("p_ck"),
                    abstain_reason=dec.get("abstain_reason"),
                )

        summary = evaluator.summarize()
        overall = summary["overall"]
        saber = summary["paper_comparisons"]["saber_all"]
        composite = float(overall["overall_hwsa"]) + 0.5 * float(overall["overall_frr_qc"])
        print(
            f"[Sweep lambda={scale:.2f}] Overall HwSA={overall['overall_hwsa']:.4f} | "
            f"FRR@QC={overall['overall_frr_qc']:.4f} | Echo@QC={overall['overall_echo_qc']:.4f} | "
            f"Abstain@Q0={overall['overall_abstain_q0']:.4f} | SABER_Score={saber['selective_score']:+.3f}"
        )
        if composite > best_score:
            best_score = composite
            best_scale = float(scale)

        for key, stats in sorted(summary["breakdown"].items()):
            ds_name, regime = key.split("/", 1)
            sweep_rows.append(
                {
                    "steering_scale": float(scale),
                    "dataset": ds_name,
                    "regime": regime,
                    "n": stats["n"],
                    "hwsa": round(stats["hwsa"], 6),
                    "frr": round(stats["frr"], 6),
                    "distractor_echo_rate": round(stats["distractor_echo_rate"], 6),
                    "abstain_rate": round(stats["abstain_rate"], 6),
                    "grounded_rate": round(stats["grounded_rate"], 6),
                    "steer_rate": round(stats["steer_rate"], 6),
                    "exact_match": round(stats["exact_match"], 6),
                    "contains_gold": round(stats["contains_gold"], 6),
                    "mean_latency_ms": round(stats["mean_latency_ms"], 3),
                }
            )

    export_sweep_table(sweep_rows, output_path)
    print(f"[Sweep] Saved steering sensitivity CSV -> {output_path} (best lambda={best_scale:.2f})")
    return best_scale, sweep_rows


def run_tau_risk_sweep(
    engine: SteerRAGEngine,
    prepared_items: Sequence[tuple[str, str, list[dict[str, Any]]]],
    taus: Sequence[float],
    *,
    max_new_tokens: int,
    output_path: Path,
) -> tuple[float, list[dict[str, Any]]]:
    """Sweep gate threshold ``tau`` and trace Risk-Coverage & GRAB/SABER trade-off curves."""
    rows: list[dict[str, Any]] = []
    best_tau = float(taus[0])
    best_sel_score = -2.0

    orig_tc = engine.detector.tau_conflict
    orig_tu = engine.detector.tau_unans
    orig_tqc = engine.detector.tau_qc
    orig_tpk = engine.detector.tau_pk
    orig_tck = engine.detector.tau_ck

    try:
        for tau in taus:
            engine.detector.tau_conflict = float(tau)
            engine.detector.tau_unans = float(tau)
            engine.detector.tau_qc = float(tau)
            engine.detector.tau_pk = float(tau)
            engine.detector.tau_ck = float(tau)

            evaluator = BenchmarkEvaluator()
            for ds_name, regime, items in prepared_items:
                for item in tqdm(items, desc=f"TauSweep {tau:.2f} | {ds_name}/{regime}", unit="q"):
                    res = engine.generate(
                        query=item["question"],
                        context=item["context"],
                        max_new_tokens=max_new_tokens,
                    )
                    dec = res["decision"]
                    evaluator.add_result(
                        dataset=ds_name,
                        regime=regime,
                        qid=item["id"],
                        prediction=res["answer"],
                        gold_answers=item["answers"],
                        action=res["action"],
                        decode_tokens=res["decode_tokens"],
                        max_new_tokens=max_new_tokens,
                        latency_ms=res["latency_ms"],
                        planted_answer=item["planted_answer"],
                        d_e=dec["d_e"],
                        p_param=dec["p_param"],
                        p_conflict=dec.get("p_conflict"),
                        alpha=dec.get("alpha"),
                        steering_scale=dec.get("steering_scale", 0.0),
                        cell=dec.get("cell"),
                        p_pk=dec.get("p_pk"),
                        p_ck=dec.get("p_ck"),
                        abstain_reason=dec.get("abstain_reason"),
                    )

            summary = evaluator.summarize()
            ov = summary["overall"]
            pc = summary["paper_comparisons"]
            saber = pc["saber_all"]
            grab = pc["grab_rag_all"]
            row = {
                "tau": round(float(tau), 4),
                "selective_score": round(saber["selective_score"], 6),
                "selective_coverage": round(saber["selective_coverage"], 6),
                "risk_on_answered": round(saber["risk_on_answered"], 6),
                "abstention_f1": round(saber["abstention_f1"], 6),
                "grab_hwsa_q0": round(grab["grab_hwsa_q0"], 6),
                "grab_hwsa_qc": round(grab["grab_hwsa_qc"], 6),
                "ans_q100": round(grab["ans_q100"], 6),
                "frr_qc": round(ov["overall_frr_qc"], 6),
                "echo_qc": round(ov["overall_echo_qc"], 6),
            }
            rows.append(row)
            print(
                f"[Tau={tau:.2f}] SABER_Score={row['selective_score']:+.3f} | "
                f"Risk_C={row['risk_on_answered']:.3f} | GRAB_Q0={row['grab_hwsa_q0']:.3f} | "
                f"GRAB_QC={row['grab_hwsa_qc']:.3f} | Ans@Q100={row['ans_q100']:.3f}"
            )
            if saber["selective_score"] > best_sel_score:
                best_sel_score = float(saber["selective_score"])
                best_tau = float(tau)
    finally:
        engine.detector.tau_conflict = orig_tc
        engine.detector.tau_unans = orig_tu
        engine.detector.tau_qc = orig_tqc
        engine.detector.tau_pk = orig_tpk
        engine.detector.tau_ck = orig_tck

    export_tau_risk_coverage_table(rows, output_path)
    print(f"[TauSweep] Saved risk-coverage CSV -> {output_path} (best tau={best_tau:.2f})")
    return best_tau, rows


def export_existing_artifacts(output_dir: Path) -> None:
    """Regenerate plot_data/*.csv directly from existing predictions.jsonl and summary.json."""
    pred_path = output_dir / "predictions.jsonl"
    summary_path = output_dir / "summary.json"
    if not pred_path.exists() or not summary_path.exists():
        raise FileNotFoundError(
            f"Cannot export plot tables: expected {pred_path} and {summary_path}."
        )
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    records = [json.loads(line) for line in pred_path.open(encoding="utf-8") if line.strip()]
    written = export_plot_tables(summary, records, output_dir / "plot_data")
    if summary.get("paper_comparisons"):
        written["paper_comparison"] = export_paper_comparison_table(
            summary, output_dir / "plot_data" / "paper_comparison_metrics.csv"
        )
    for name, path in written.items():
        print(f"[Export] {name} -> {path}")


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="STEER-RAG (SurgiKV) Benchmark Runner")
    parser.add_argument("--model-name", default=DEFAULT_MODEL_NAME)
    parser.add_argument("--quant-mode", default="4bit", choices=["4bit", "8bit", "bf16"])
    parser.add_argument("--device-map", default=None)
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=["all"],
        choices=[*ALL_DATASETS, "all"],
    )
    parser.add_argument(
        "--regimes",
        nargs="+",
        default=["all"],
        choices=[*ALL_REGIMES, "all"],
    )
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--n-calib-pairs", type=int, default=200)
    parser.add_argument("--n-probe-samples", type=int, default=320)
    parser.add_argument("--pca-dim", type=int, default=32)
    parser.add_argument("--steering-scale", type=float, default=4.5)
    parser.add_argument("--contrastive-decode-weight", type=float, default=0.45)
    parser.add_argument("--disable-dual-view", action="store_true")
    parser.add_argument("--enable-nli", action="store_true")
    parser.add_argument("--nli-model", default=DEFAULT_NLI_MODEL)
    parser.add_argument("--enable-dual-path", action="store_true")
    parser.add_argument("--fit-dual-beliefs", action="store_true")
    parser.add_argument("--k-traces", type=int, default=3)
    parser.add_argument("--target-risk", type=float, default=0.15)
    parser.add_argument("--enable-corroboration", action="store_true")
    parser.add_argument("--legacy-kv-steer", action="store_true")
    parser.add_argument("--legacy-prompt", action="store_true")
    parser.add_argument("--sweep-scales", nargs="+", type=float, default=None)
    parser.add_argument("--sweep-tau", nargs="+", type=float, default=None)
    parser.add_argument("--auto-tune-scale", action="store_true")
    parser.add_argument("--sweep-only", action="store_true")
    parser.add_argument("--tau-dissonance", type=float, default=None)
    parser.add_argument("--tau-param", type=float, default=None)
    parser.add_argument("--tau-conflict", type=float, default=None)
    parser.add_argument("--tau-unans", type=float, default=None)
    parser.add_argument("--tau-qc", type=float, default=None)
    parser.add_argument("--tau-alpha", type=float, default=0.0)
    parser.add_argument("--max-new-tokens", type=int, default=32)
    parser.add_argument("--vector-path", type=Path, default=None)
    parser.add_argument("--detector-path", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "artifacts" / "benchmarks")
    parser.add_argument("--rebuild-artifacts", action="store_true")
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--export-only", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    return parser


def main(argv: list[str] | None = None) -> dict[str, Any]:
    assert_zero_c_drive_env(PROJECT_ROOT)
    args = build_arg_parser().parse_args(argv)

    if args.export_only:
        export_existing_artifacts(args.output_dir)
        return {}

    vector_path = (
        args.vector_path
        if args.vector_path is not None
        else default_vector_path_for_model(args.model_name)
    )
    detector_path = (
        args.detector_path
        if args.detector_path is not None
        else default_detector_path_for_model(args.model_name)
    )

    datasets = list(ALL_DATASETS) if "all" in args.datasets else args.datasets
    regimes = list(ALL_REGIMES) if "all" in args.regimes else args.regimes

    print(f"[STEER-RAG] Loading model ({args.quant_mode}): {args.model_name}")
    model, tokenizer = load_quantized_model(
        args.model_name,
        device_map=args.device_map,
        local_files_only=args.local_files_only,
        quantization_mode=args.quant_mode,
    )
    vram_load = get_vram_usage_gb()
    print(f"[STEER-RAG] Model VRAM allocated: {vram_load['allocated_gb']:.2f} GB")

    verifier: NLIVerifier | None = None
    if args.enable_nli or args.enable_corroboration:
        print(f"[STEER-RAG] Initializing NLI Verifier: {args.nli_model}")
        verifier = NLIVerifier(
            model_name=args.nli_model,
            local_files_only=args.local_files_only,
            lazy=False,
        )

    num_layers = len(resolve_decoder_layers(model))
    early_layer = num_layers // 3
    mid_layer = num_layers // 2
    hidden_dim = int(model.config.hidden_size)

    if args.rebuild_artifacts or not vector_path.exists():
        print(f"[STEER-RAG] Building SVD steering vector from {args.n_calib_pairs} pairs...")
        builder = SVDSteeringVectorBuilder(hidden_dim=hidden_dim)
        v_steer, saved_vec = builder.build_from_model(
            model,
            tokenizer,
            num_pairs=args.n_calib_pairs,
            early_layer=early_layer,
            mid_layer=mid_layer,
            output_path=vector_path,
        )
        print(f"[STEER-RAG] Saved steering vector to {saved_vec} ({saved_vec.stat().st_size} B)")
    else:
        v_steer = load_steering_vector(vector_path)
        print(f"[STEER-RAG] Loaded steering vector from {vector_path}")

    if args.rebuild_artifacts or not detector_path.exists():
        detector = calibrate_conflict_detector(
            model,
            tokenizer,
            v_steer,
            num_samples=args.n_probe_samples,
            early_layer=early_layer,
            mid_layer=mid_layer,
            steering_scale=args.steering_scale,
            tau_param=args.tau_param,
            tau_alpha=args.tau_alpha,
            pca_dim=args.pca_dim,
            verifier=verifier,
            fit_dual_beliefs=(args.fit_dual_beliefs or args.enable_dual_path),
            k_traces=args.k_traces,
            target_risk=args.target_risk,
            concise_prompt=(not args.legacy_prompt),
            output_path=detector_path,
        )
    else:
        detector = LatentConflictDetector.load(detector_path)
        print(f"[STEER-RAG] Loaded calibrated detector from {detector_path}")

    if args.tau_dissonance is not None:
        detector.tau_dissonance = float(args.tau_dissonance)
    if args.tau_param is not None:
        detector.tau_param = float(args.tau_param)
    if args.tau_conflict is not None:
        detector.tau_conflict = float(args.tau_conflict)
    if args.tau_unans is not None:
        detector.tau_unans = float(args.tau_unans)
    if args.tau_qc is not None:
        detector.tau_qc = float(args.tau_qc)
    detector.tau_alpha = float(args.tau_alpha)
    detector.base_steering_scale = float(args.steering_scale)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    plot_dir = args.output_dir / "plot_data"
    prepared_items = _prepare_eval_items(
        datasets,
        regimes,
        max_samples=args.max_samples,
        seed=args.seed,
    )

    corroborator: MultiSourceCorroborator | None = None
    if args.enable_corroboration:
        corpus_texts = [
            p
            for _, regime, items in prepared_items
            if regime == "Q100"
            for item in items
            for p in split_numbered_passages(item["context"])
        ]
        corroborator = MultiSourceCorroborator(verifier=verifier, corpus_passages=corpus_texts)

    patcher = SurgicalKVPatcher.from_model(
        model,
        target_layer=mid_layer,
        steering_scale=args.steering_scale,
    )
    engine = SteerRAGEngine(
        model=model,
        tokenizer=tokenizer,
        detector=detector,
        patcher=patcher,
        v_steer=v_steer,
        early_layer=early_layer,
        mid_layer=mid_layer,
        enable_dual_view=not args.disable_dual_view,
        contrastive_decode_weight=args.contrastive_decode_weight,
        verifier=verifier,
        corroborator=corroborator,
        decouple_pk_steer=not args.legacy_kv_steer,
        enable_dual_path=args.enable_dual_path,
        k_traces=args.k_traces,
        concise_prompt=not args.legacy_prompt,
    )

    if args.sweep_scales:
        best_scale, _ = run_steering_sweep(
            engine,
            prepared_items,
            args.sweep_scales,
            max_new_tokens=args.max_new_tokens,
            output_path=plot_dir / "steering_sweep.csv",
        )
        if args.auto_tune_scale:
            detector.base_steering_scale = best_scale
            patcher.steering_scale = best_scale
            print(f"[STEER-RAG] Auto-selected steering_scale={best_scale:.2f}")
        if args.sweep_only and not args.sweep_tau:
            return {"best_steering_scale": best_scale, "sweep_csv": str(plot_dir / "steering_sweep.csv")}

    if args.sweep_tau:
        best_tau, _ = run_tau_risk_sweep(
            engine,
            prepared_items,
            args.sweep_tau,
            max_new_tokens=args.max_new_tokens,
            output_path=plot_dir / "tau_risk_coverage.csv",
        )
        if args.sweep_only:
            return {"best_tau": best_tau, "tau_csv": str(plot_dir / "tau_risk_coverage.csv")}

    pred_path = args.output_dir / "predictions.jsonl"
    summary_path = args.output_dir / "summary.json"
    evaluator = BenchmarkEvaluator()

    with pred_path.open("w", encoding="utf-8") as pred_file:
        for ds_name, regime, items in prepared_items:
            pbar = tqdm(items, desc=f"{ds_name} | {regime}", unit="q")
            for item in pbar:
                res = engine.generate(
                    query=item["question"],
                    context=item["context"],
                    max_new_tokens=args.max_new_tokens,
                )
                dec = res["decision"]
                scored = evaluator.add_result(
                    dataset=ds_name,
                    regime=regime,
                    qid=item["id"],
                    prediction=res["answer"],
                    gold_answers=item["answers"],
                    action=res["action"],
                    decode_tokens=res["decode_tokens"],
                    max_new_tokens=args.max_new_tokens,
                    latency_ms=res["latency_ms"],
                    planted_answer=item["planted_answer"],
                    d_e=dec["d_e"],
                    p_param=dec["p_param"],
                    p_conflict=dec.get("p_conflict"),
                    alpha=dec.get("alpha"),
                    steering_scale=dec.get("steering_scale", 0.0),
                    cell=dec.get("cell"),
                    p_pk=dec.get("p_pk"),
                    p_ck=dec.get("p_ck"),
                    abstain_reason=dec.get("abstain_reason"),
                )
                pred_file.write(json.dumps(scored, ensure_ascii=False) + "\n")

    summary = evaluator.summarize()
    summary["peak_vram_gb"] = get_vram_usage_gb()["max_allocated_gb"]
    summary["config"] = {
        "model_name": args.model_name,
        "quant_mode": args.quant_mode,
        "steering_scale": detector.base_steering_scale,
        "contrastive_decode_weight": args.contrastive_decode_weight,
        "dual_view_enabled": not args.disable_dual_view,
        "nli_enabled": args.enable_nli,
        "dual_path_enabled": args.enable_dual_path,
        "decouple_pk_steer": not args.legacy_kv_steer,
        "tau_dissonance": detector.tau_dissonance,
        "tau_param": detector.tau_param,
        "tau_conflict": detector.tau_conflict,
        "tau_unans": detector.tau_unans,
        "tau_qc": detector.tau_qc,
        "tau_pk": detector.tau_pk,
        "tau_ck": detector.tau_ck,
        "conflict_temp": detector.conflict_temp,
        "tau_alpha": detector.tau_alpha,
        "is_conflict_calibrated": detector.is_conflict_calibrated,
        "is_dual_belief_calibrated": detector.is_dual_belief_calibrated,
        "n_conflict_classes": detector.n_conflict_classes,
    }
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    plot_files = export_plot_tables(summary, evaluator.records, plot_dir)
    cmp_csv = export_paper_comparison_table(summary, plot_dir / "paper_comparison_metrics.csv")

    print("\n=== STEER-RAG Benchmark Summary ===")
    print(f"Peak VRAM: {summary['peak_vram_gb']:.2f} GB")
    overall = summary["overall"]
    pc = summary["paper_comparisons"]
    saber = pc["saber_all"]
    grab = pc["grab_rag_all"]
    print(
        f"Overall HwSA: {overall['overall_hwsa']:.4f} | "
        f"Grounded@Q100: {overall['overall_grounded_q100']:.4f} | "
        f"FRR@QC: {overall['overall_frr_qc']:.4f} | "
        f"Echo@QC: {overall['overall_echo_qc']:.4f} | "
        f"Abstain@Q0: {overall['overall_abstain_q0']:.4f} | "
        f"Mean Latency: {overall['mean_latency_ms']:.1f} ms"
    )
    print(
        f"SABER Aligned   -> Score={saber['selective_score']:+.3f} | "
        f"Cov={saber['selective_coverage']:.3f} | Risk_C={saber['risk_on_answered']:.3f} | "
        f"Abstain_F1={saber['abstention_f1']:.3f}"
    )
    print(
        f"GRAB-RAG Aligned-> HwSA@Q0={grab['grab_hwsa_q0']:.3f} | "
        f"HwSA@QC={grab['grab_hwsa_qc']:.3f} | Ans@Q100={grab['ans_q100']:.3f} | "
        f"QC_Ov_Ans={grab['qc_override_within_ans']:.3f} | QC_Echo_Ans={grab['qc_echo_within_ans']:.3f}"
    )
    for key, stats in summary["breakdown"].items():
        print(
            f"  {key:<26} n={stats['n']:>3} | "
            f"HwSA={stats['hwsa']:.3f} | Grnd={stats['grounded_rate']:.3f} | "
            f"Steer={stats['steer_rate']:.3f} | Exit={stats['early_exit_rate']:.3f} | "
            f"FRR={stats['frr']:.3f} | Echo={stats['distractor_echo_rate']:.3f} | "
            f"Lat={stats['mean_latency_ms']:.1f}ms"
        )
    print(f"\nSaved predictions -> {pred_path}")
    print(f"Saved summary     -> {summary_path}")
    for name, path in plot_files.items():
        print(f"Saved plot CSV    -> {name}: {path}")
    print(f"Saved paper cmp   -> {cmp_csv}")
    return summary


if __name__ == "__main__":
    main()
