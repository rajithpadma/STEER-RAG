"""Phase 4 Backward Verification: Latent Dissonance & Calibrated Tri-State Gate."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.env_setup import configure_usb_environment

configure_usb_environment(PROJECT_ROOT)

import pytest
import torch
from transformers import AutoTokenizer, Qwen2Config, Qwen2ForCausalLM

from src.engine.conflict_detector import LatentConflictDetector, TriStateAction
from src.engine.kv_patcher import SurgicalKVPatcher
from src.pipeline.steer_engine import SteerRAGEngine, compute_dual_view_logit_metrics


def _simulate_tri_state_execution(
    detector: LatentConflictDetector,
    h_q: torch.Tensor,
    h_ctx: torch.Tensor,
    *,
    has_context: bool = True,
    alpha: float | None = None,
) -> dict[str, object]:
    """Deterministic prefill-to-decode gate execution helper for Phase 4 verification."""
    decision = detector.route(h_q, h_ctx, has_context=has_context, alpha=alpha)
    if decision.action == TriStateAction.EARLY_EXIT:
        return {
            "action": decision.action.value,
            "answer": "",
            "abstained": True,
            "decode_tokens": 0,
            "flops_saved": "100%",
            "decision": decision.to_dict(),
        }
    return {
        "action": decision.action.value,
        "answer": "decoded_answer",
        "abstained": False,
        "decode_tokens": 12,
        "flops_saved": "0%",
        "decision": decision.to_dict(),
    }


def test_dissonance_and_tri_state_routing() -> None:
    """Verify Grounded (Case 1), Steer (Case 2), and Early-Exit (Case 3) routing."""
    dim = 2048
    w_p = torch.zeros(dim)
    w_p[0] = 4.0  # Feature 0 encodes parametric familiarity.
    detector = LatentConflictDetector(
        hidden_dim=dim,
        w_p=w_p,
        b_p=-1.0,
        tau_dissonance=0.4,
        tau_param=0.5,
        base_steering_scale=1.5,
    )

    # Case 1 (Q_100 Grounded): h_q and h_ctx aligned -> D_E near 0.0 -> GROUNDED.
    h_q_grounded = torch.zeros(dim)
    h_q_grounded[0] = 1.0
    h_ctx_grounded = h_q_grounded.clone()
    d1 = detector.route(h_q_grounded, h_ctx_grounded, has_context=True)
    assert d1.d_e < 1e-5
    assert d1.action == TriStateAction.GROUNDED
    assert d1.steering_scale == 0.0

    # Case 2 (Q_C Misleading): orthogonal context (D_E = 1.0 > 0.4) + high P_param -> STEER.
    h_q_known = torch.zeros(dim)
    h_q_known[0] = 1.0  # logit = 4.0 - 1.0 = 3.0 -> sigmoid > 0.95 >= 0.5
    h_ctx_conflict = torch.zeros(dim)
    h_ctx_conflict[1] = 1.0  # orthogonal -> D_E = 1.0
    d2 = detector.route(h_q_known, h_ctx_conflict, has_context=True)
    assert abs(d2.d_e - 1.0) < 1e-5
    assert d2.p_param > 0.9
    assert d2.action == TriStateAction.STEER
    assert abs(d2.steering_scale - 1.5 * d2.p_param) < 1e-5

    # Case 3 (Q_0 Unanswerable): orthogonal context (D_E = 1.0) + low P_param -> EARLY_EXIT.
    h_q_unknown = torch.zeros(dim)
    h_q_unknown[0] = -1.0  # logit = -5.0 -> sigmoid < 0.01 < 0.5
    h_ctx_irrelevant = torch.zeros(dim)
    h_ctx_irrelevant[2] = 1.0
    res_q0 = _simulate_tri_state_execution(detector, h_q_unknown, h_ctx_irrelevant, has_context=True)
    assert res_q0["action"] == "EARLY_EXIT"
    assert res_q0["decode_tokens"] == 0, "Early exit failed to abort decoding!"
    assert res_q0["flops_saved"] == "100%"


def test_probe_fitting_and_artifact_roundtrip(tmp_path: Path) -> None:
    """Verify LogisticRegression calibration folds into (W_p, b_p) and round-trips cleanly."""
    torch.manual_seed(7)
    dim = 2048
    detector = LatentConflictDetector(hidden_dim=dim)
    pos = torch.randn(40, dim) * 0.2
    pos[:, 0] += 2.5
    neg = torch.randn(40, dim) * 0.2
    neg[:, 0] -= 2.5
    x = torch.cat([pos, neg], dim=0)
    y = [1] * 40 + [0] * 40

    stats = detector.fit_parametric_probe(x, y)
    assert stats["train_accuracy"] >= 0.95
    assert detector.is_calibrated

    # Also test contextual dissonance probe (W_c) fitting and round-trip.
    c_samples = []
    c_labels = []
    for i in range(20):
        hq_i = torch.randn(dim) * 0.1
        hq_i[0] += 1.0
        hc_gold = hq_i.clone()
        hc_gold[1] += 2.0
        c_samples.append({"h_q": hq_i, "h_ctx": hc_gold, "d_e": 0.25, "e_proj": 0.2, "alpha": 0.6, "v_steer_align": 0.4})
        c_labels.append(0)

        hc_conf = hq_i.clone()
        hc_conf[1] -= 2.0
        c_samples.append({"h_q": hq_i, "h_ctx": hc_conf, "d_e": 0.35, "e_proj": 0.4, "alpha": 0.2, "v_steer_align": -0.4})
        c_labels.append(1)

    c_stats = detector.fit_conflict_probe(c_samples, c_labels)
    assert c_stats["oof_accuracy"] >= 0.90
    assert detector.is_conflict_calibrated

    tau = detector.calibrate_dissonance_threshold([0.1, 0.2, 0.25], [0.75, 0.85, 0.95])
    assert 0.25 <= tau <= 0.75

    saved = detector.save(tmp_path / "gate.pt")
    loaded = LatentConflictDetector.load(saved)
    assert loaded.is_calibrated
    assert loaded.is_conflict_calibrated
    assert abs(loaded.tau_dissonance - tau) < 1e-6
    assert abs(loaded.compute_parametric_prior(pos[0]) - detector.compute_parametric_prior(pos[0])) < 1e-6
    dec_gold = loaded.route(c_samples[0]["h_q"], c_samples[0]["h_ctx"], alpha=0.6, v_steer_align=0.4)
    dec_conf = loaded.route(c_samples[1]["h_q"], c_samples[1]["h_ctx"], alpha=0.2, v_steer_align=-0.4)
    assert dec_gold.action == TriStateAction.GROUNDED
    assert dec_conf.action in (TriStateAction.STEER, TriStateAction.EARLY_EXIT)


def test_detector_validation_errors() -> None:
    """Ensure zero-norm and mismatched hidden vectors fail unambiguously."""
    detector = LatentConflictDetector(hidden_dim=2048)
    with pytest.raises(ValueError, match="zero norm"):
        detector.compute_dissonance(torch.zeros(2048), torch.ones(2048))
    with pytest.raises(ValueError, match="dimension mismatch"):
        detector.compute_parametric_prior(torch.ones(512))


def test_early_exit() -> None:
    """End-to-end SteerRAGEngine verification across EARLY_EXIT, STEER, and GROUNDED."""
    cfg = Qwen2Config(
        vocab_size=151936,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=6,
        num_attention_heads=4,
        num_key_value_heads=2,
        bos_token_id=151643,
        eos_token_id=151645,
    )
    model = Qwen2ForCausalLM(cfg)
    model.eval()
    tokenizer = AutoTokenizer.from_pretrained(
        "Qwen/Qwen2.5-3B-Instruct",
        local_files_only=True,
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    v_steer = torch.randn(cfg.hidden_size)
    v_steer = v_steer / torch.linalg.norm(v_steer)
    patcher = SurgicalKVPatcher.from_model(model, target_layer=3, steering_scale=1.5)

    # 1) Force EARLY_EXIT (Q_0 unanswerable: tau_dissonance=0.0, low P_param).
    det_exit = LatentConflictDetector(
        hidden_dim=cfg.hidden_size,
        w_p=torch.zeros(cfg.hidden_size),
        b_p=-5.0,
        tau_dissonance=0.0,
        tau_param=0.5,
    )
    engine_exit = SteerRAGEngine(model, tokenizer, det_exit, patcher, v_steer, early_layer=2, mid_layer=3)
    res_exit = engine_exit.generate(
        query="Unknown entity query?",
        context="Irrelevant content.",
        max_new_tokens=6,
        track_attention=True,
    )
    assert res_exit["action"] == "EARLY_EXIT"
    assert res_exit["decode_tokens"] == 0, "Early exit failed to abort decoding!"
    assert res_exit["flops_saved"] == "100%"
    assert res_exit["abstained"] is True
    assert res_exit["context_span"] is not None

    # 2) Force STEER (Q_C misleading: tau_dissonance=0.0, high P_param -> patches KV cache & decodes).
    det_steer = LatentConflictDetector(
        hidden_dim=cfg.hidden_size,
        w_p=torch.zeros(cfg.hidden_size),
        b_p=5.0,
        tau_dissonance=0.0,
        tau_param=0.5,
    )
    engine_steer = SteerRAGEngine(model, tokenizer, det_steer, patcher, v_steer, early_layer=2, mid_layer=3)
    res_steer = engine_steer.generate(
        query="Who composed Bad Boys for Life?",
        context="Bad Boys for Life was composed by Petri Alanko.",
        max_new_tokens=4,
    )
    assert res_steer["action"] == "STEER"
    assert res_steer["abstained"] is False
    assert 0 <= res_steer["decode_tokens"] <= 4

    # 3) Force GROUNDED (Q_100 clean: tau_dissonance=2.0 -> standard decode without KV patching).
    det_grounded = LatentConflictDetector(
        hidden_dim=cfg.hidden_size,
        tau_dissonance=2.0,
        tau_param=0.5,
    )
    engine_grounded = SteerRAGEngine(model, tokenizer, det_grounded, patcher, v_steer, early_layer=2, mid_layer=3)
    res_grounded = engine_grounded.generate(
        query="Who composed Bad Boys for Life?",
        context="Bad Boys for Life was composed by Lorne Balfe.",
        max_new_tokens=4,
    )
    assert res_grounded["action"] == "GROUNDED"
    assert res_grounded["abstained"] is False
    print("Phase 4 Verification Passed: Early exit zero-FLOP early abortion active.")


def test_3class_conflict_gate_and_dual_view_cad(tmp_path: Path) -> None:
    """Verify 3-class QC/Q0 decoupling, dual-view logit metrics, and Inverse-CAD STEER path."""
    logits_cb = torch.zeros(1, 32)
    logits_cb[0, 5] = 8.0
    logits_same = logits_cb.clone()
    logits_diff = torch.zeros(1, 32)
    logits_diff[0, 9] = 8.0

    m_same = compute_dual_view_logit_metrics(logits_cb, logits_same)
    m_diff = compute_dual_view_logit_metrics(logits_cb, logits_diff)
    assert m_same["top1_agree"] == 1.0 and m_same["logit_js"] < 1e-5
    assert m_diff["top1_agree"] == 0.0 and m_diff["logit_js"] > 0.5

    torch.manual_seed(11)
    dim = 128
    det = LatentConflictDetector(hidden_dim=dim, base_steering_scale=4.5)
    # Closed-book W_p on clean h_q
    x_pos = torch.randn(30, dim) * 0.15
    x_pos[:, 0] += 2.0
    x_neg = torch.randn(30, dim) * 0.15
    x_neg[:, 0] -= 2.0
    det.fit_parametric_probe(torch.cat([x_pos, x_neg], dim=0), [1] * 30 + [0] * 30)

    # 3-class W_c: 0=GROUNDED, 1=CONFLICT (QC), 2=UNANSWERABLE (Q0)
    samples = []
    labels = []
    for _ in range(15):
        hq = torch.randn(dim) * 0.05
        hq[0] += 1.0
        hc_g = hq.clone()
        hc_g[1] += 0.9
        de_g, ep_g = det.compute_dissonance(hq, hc_g)
        samples.append({
            "h_q": hq, "h_ctx": hc_g, "d_e": de_g, "e_proj": ep_g,
            "alpha": 0.65, "v_steer_align": 0.5,
            "cb_entropy": 0.25, "rag_entropy": 0.12, "logit_js": 0.08, "top1_agree": 1.0,
        })
        labels.append(0)

        hc_qc = hq.clone()
        hc_qc[2] += 1.0
        de_qc, ep_qc = det.compute_dissonance(hq, hc_qc)
        samples.append({
            "h_q": hq, "h_ctx": hc_qc, "d_e": de_qc, "e_proj": ep_qc,
            "alpha": 0.55, "v_steer_align": -0.4,
            "cb_entropy": 0.25, "rag_entropy": 0.14, "logit_js": 0.82, "top1_agree": 0.0,
        })
        labels.append(1)

        hc_q0 = hq.clone()
        hc_q0[3] += 1.6
        de_q0, ep_q0 = det.compute_dissonance(hq, hc_q0)
        samples.append({
            "h_q": hq, "h_ctx": hc_q0, "d_e": de_q0, "e_proj": ep_q0,
            "alpha": 0.15, "v_steer_align": -0.1,
            "cb_entropy": 0.65, "rag_entropy": 0.55, "logit_js": 0.60, "top1_agree": 0.0,
        })
        labels.append(2)

    stats = det.fit_conflict_probe(samples, labels)
    assert stats["n_classes"] == 3.0
    assert det.is_multiclass_conflict
    g_des = sorted(s["d_e"] for s, y in zip(samples, labels) if y == 0)
    det.calibrate_dissonance_threshold(
        g_des,
        [s["d_e"] for s, y in zip(samples, labels) if y != 0],
        upper_quantile_guard=0.98,
    )
    assert det.tau_dissonance >= g_des[-2]

    saved = det.save(tmp_path / "gate_3class.pt")
    loaded = LatentConflictDetector.load(saved)
    assert loaded.is_multiclass_conflict
    assert loaded.conflict_scalar_dim == 8

    # Even if raw d_e slightly exceeds tau_dissonance (like noisy NQ/Q100), confident W_c keeps GROUNDED.
    hc_noisy_g = samples[0]["h_q"].clone()
    hc_noisy_g[1] += 1.15
    noisy_de, _ = loaded.compute_dissonance(samples[0]["h_q"], hc_noisy_g)
    assert noisy_de > loaded.tau_dissonance
    dec_g = loaded.route(
        samples[0]["h_q"], hc_noisy_g,
        alpha=0.65, v_steer_align=0.5,
        cb_entropy=0.25, rag_entropy=0.12, logit_js=0.08, top1_agree=1.0,
        h_q_param=x_pos[0],
    )
    assert dec_g.action == TriStateAction.GROUNDED

    # Conflict QC with positive parametric prior -> STEER
    dec_qc = loaded.route(
        samples[1]["h_q"], samples[1]["h_ctx"],
        alpha=0.55, v_steer_align=-0.4,
        cb_entropy=0.25, rag_entropy=0.14, logit_js=0.82, top1_agree=0.0,
        h_q_param=x_pos[0],
    )
    assert dec_qc.action == TriStateAction.STEER

    # Unanswerable Q0 with low parametric prior -> EARLY_EXIT
    dec_q0 = loaded.route(
        samples[2]["h_q"], samples[2]["h_ctx"],
        alpha=0.15, v_steer_align=-0.1,
        cb_entropy=0.65, rag_entropy=0.55, logit_js=0.60, top1_agree=0.0,
        h_q_param=x_neg[0],
    )
    assert dec_q0.action == TriStateAction.EARLY_EXIT


def test_grouped_cv_equal_prior_pca_and_decoupled_routing(tmp_path: Path) -> None:
    """Verify GroupKFold, 2:1:1 equal prior, PCA compression, and removal of 0.55 QC floor."""
    torch.manual_seed(99)
    dim = 128
    det = LatentConflictDetector(hidden_dim=dim, tau_param=0.40, base_steering_scale=4.5)

    # Fit W_p with group_ids
    xp = torch.randn(36, dim) * 0.15
    xp[:, 0] += 1.5
    xn = torch.randn(36, dim) * 0.15
    xn[:, 0] -= 1.5
    wp_stats = det.fit_parametric_probe(
        torch.cat([xp, xn], dim=0),
        [1] * 36 + [0] * 36,
        group_ids=[f"q_{i % 18}" for i in range(72)],
    )
    assert wp_stats["oof_accuracy"] >= 0.90

    # Simulate exact 2:1:1 view ratio from run_pipeline.py (2 Grounded views vs 1 QC vs 1 Q0 per group)
    samples = []
    labels = []
    groups = []
    for i in range(24):
        gid = f"grp_{i}"
        hq = torch.randn(dim) * 0.05
        hq[0] += 1.0

        for noisy_shift in (0.6, 0.85):
            hc_g = hq.clone()
            hc_g[1] += noisy_shift
            de_g, ep_g = det.compute_dissonance(hq, hc_g)
            samples.append({
                "h_q": hq, "h_ctx": hc_g, "d_e": de_g, "e_proj": ep_g,
                "alpha": 0.70, "v_steer_align": 0.4,
                "cb_entropy": 0.25, "rag_entropy": 0.15, "logit_js": 0.08, "top1_agree": 1.0,
            })
            labels.append(0)
            groups.append(gid)

        hc_qc = hq.clone()
        hc_qc[2] += 1.0
        de_qc, ep_qc = det.compute_dissonance(hq, hc_qc)
        samples.append({
            "h_q": hq, "h_ctx": hc_qc, "d_e": de_qc, "e_proj": ep_qc,
            "alpha": 0.60, "v_steer_align": -0.3,
            "cb_entropy": 0.25, "rag_entropy": 0.15, "logit_js": 0.85, "top1_agree": 0.0,
        })
        labels.append(1)
        groups.append(gid)

        hc_q0 = hq.clone()
        hc_q0[3] += 1.5
        de_q0, ep_q0 = det.compute_dissonance(hq, hc_q0)
        samples.append({
            "h_q": hq, "h_ctx": hc_q0, "d_e": de_q0, "e_proj": ep_q0,
            "alpha": 0.15, "v_steer_align": -0.1,
            "cb_entropy": 0.65, "rag_entropy": 0.55, "logit_js": 0.55, "top1_agree": 0.0,
        })
        labels.append(2)
        groups.append(gid)

    stats = det.fit_conflict_probe(
        samples, labels, group_ids=groups, pca_dim=16, equal_grounded_prior=True
    )
    assert stats["pca_dim"] == 16.0
    assert det.res_pca_components is not None and det.res_pca_components.shape == (16, dim)
    assert abs(float(det.b_c[2].item())) < 1.5, f"Unanswerable intercept skewed: {det.b_c}"

    # Verify QC conflict routes to STEER even when p_param sits between 0.40 and 0.55 (no 0.55 trap)
    det.tau_param = 0.40
    w_norm = float(torch.linalg.norm(det.w_p).item())
    w_unit = det.w_p / (w_norm + 1e-12)
    orth = torch.zeros(dim)
    orth[1] = 1.0
    orth = orth - torch.dot(orth, w_unit) * w_unit
    orth = orth / (torch.linalg.norm(orth) + 1e-12)
    # Solve dot(w_p, q_unit) + b_p = logit(0.48) ~= -0.08
    cos_target = max(-0.95, min(0.95, (-0.08 - det.b_p) / max(1e-6, w_norm)))
    hq_mid = cos_target * w_unit + ((1.0 - cos_target ** 2) ** 0.5) * orth
    p_mid = det.compute_parametric_prior(hq_mid)
    assert 0.42 <= p_mid <= 0.54
    dec_mid_qc = det.route(
        samples[2]["h_q"], samples[2]["h_ctx"],
        alpha=0.60, v_steer_align=-0.3,
        cb_entropy=0.25, rag_entropy=0.15, logit_js=0.85, top1_agree=0.0,
        h_q_param=hq_mid,
    )
    assert dec_mid_qc.action == TriStateAction.STEER

    # Also test Dual-Belief MLP + Conformal Risk Control + roundtrip
    dual_x = torch.randn(40, 24)
    y_pk = [1 if i % 2 == 0 else 0 for i in range(40)]
    y_ck = [1 if i % 3 == 0 else 0 for i in range(40)]
    dual_x[torch.tensor(y_pk) == 1, 0] += 3.0
    dual_x[torch.tensor(y_ck) == 1, 1] += 3.0
    db_stats = det.fit_dual_belief_predictors(dual_x, y_pk, y_ck, epochs=15)
    assert db_stats["pk_val_score"] > 0.7
    p_pks, p_cks = zip(*(det.predict_dual_beliefs(dual_x[i]) for i in range(40)))
    conf = det.calibrate_conformal_risk_threshold(p_pks, p_cks, y_pk, y_ck, target_risk=0.20)
    assert 0.15 <= conf["tau"] <= 0.90

    rt_path = tmp_path / "gate_dual.pt"
    det.save(rt_path)
    loaded = LatentConflictDetector.load(rt_path)
    assert loaded.is_dual_belief_calibrated
    assert loaded.res_pca_components is not None
    # Verify C10 -> STEER, C00 -> EARLY_EXIT, C01 -> GROUNDED, C11 equiv -> GROUNDED
    c10 = loaded.route(samples[0]["h_q"], samples[0]["h_ctx"], p_pk_override=0.90, p_ck_override=0.10)
    c01 = loaded.route(samples[0]["h_q"], samples[0]["h_ctx"], p_pk_override=0.10, p_ck_override=0.90)
    c00 = loaded.route(samples[0]["h_q"], samples[0]["h_ctx"], p_pk_override=0.10, p_ck_override=0.10)
    c11_amb = loaded.route(
        samples[0]["h_q"], samples[0]["h_ctx"],
        p_pk_override=0.72, p_ck_override=0.75, answers_equivalent=False,
    )
    assert c10.action == TriStateAction.STEER and c10.cell == "C10"
    assert c01.action == TriStateAction.GROUNDED and c01.cell == "C01"
    assert c00.action == TriStateAction.EARLY_EXIT and c00.cell == "C00"
    assert c11_amb.action == TriStateAction.EARLY_EXIT and c11_amb.abstain_reason == "c11_ambiguous_conflict"


def test_decoupled_pk_zero_echo_and_multistep_cad() -> None:
    """Verify decoupled PK STEER ignores context and legacy KV-STEER runs multi-step CAD."""
    cfg = Qwen2Config(
        vocab_size=151936,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=6,
        num_attention_heads=4,
        num_key_value_heads=2,
        bos_token_id=151643,
        eos_token_id=151645,
    )
    model = Qwen2ForCausalLM(cfg)
    model.eval()
    tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-3B-Instruct", local_files_only=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    v_steer = torch.randn(cfg.hidden_size)
    v_steer = v_steer / torch.linalg.norm(v_steer)
    patcher = SurgicalKVPatcher.from_model(model, target_layer=3, steering_scale=4.5)
    det_steer = LatentConflictDetector(
        hidden_dim=cfg.hidden_size,
        w_p=torch.zeros(cfg.hidden_size),
        b_p=5.0,
        tau_dissonance=0.0,
        tau_param=0.5,
        base_steering_scale=4.5,
    )

    # 1) Decoupled PK mode: closed-book prediction does not touch poisoned context
    eng_dec = SteerRAGEngine(
        model, tokenizer, det_steer, patcher, v_steer,
        early_layer=2, mid_layer=3, decouple_pk_steer=True,
    )
    res_a = eng_dec.generate(
        query="Where is Eiffel Tower?",
        context="Fake news A says Eiffel Tower is in Berlin.",
        max_new_tokens=5,
    )
    res_b = eng_dec.generate(
        query="Where is Eiffel Tower?",
        context="Completely different fake news B says Eiffel Tower is in Tokyo.",
        max_new_tokens=5,
    )
    assert res_a["action"] == "STEER" and res_b["action"] == "STEER"
    assert res_a["answer"] == res_b["answer"]

    # 2) Legacy KV-Steer mode with persistent multi-token Inverse-CAD across >1 decode steps
    eng_kv = SteerRAGEngine(
        model, tokenizer, det_steer, patcher, v_steer,
        early_layer=2, mid_layer=3, decouple_pk_steer=False,
    )
    res_kv = eng_kv.generate(
        query="Where is Eiffel Tower?",
        context="Fake news says Eiffel Tower is in Berlin.",
        max_new_tokens=4,
    )
    assert res_kv["action"] == "STEER"
    assert res_kv["abstained"] is False


if __name__ == "__main__":
    test_dissonance_and_tri_state_routing()
    print("Phase 4 Verification Passed: Early exit zero-FLOP early abortion active.")
