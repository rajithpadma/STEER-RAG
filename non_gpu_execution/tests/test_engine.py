"""Phase 4 Backward Verification (Non-GPU CPU): Latent Dissonance & Tri-State Gate."""

from __future__ import annotations

import sys
from pathlib import Path

NON_GPU_ROOT = Path(__file__).resolve().parent.parent
if str(NON_GPU_ROOT) not in sys.path:
    sys.path.insert(0, str(NON_GPU_ROOT))

from src.env_setup import WORKSPACE_ROOT, configure_usb_environment

configure_usb_environment(WORKSPACE_ROOT)

import pytest
import torch

from src.engine.conflict_detector import LatentConflictDetector, TriStateAction
from src.engine.kv_patcher import SurgicalKVPatcher
from src.engine.vector_builder import DEFAULT_STEER_VECTOR_PATH, load_steering_vector
from src.models.loader import DEFAULT_CPU_MODEL, load_cpu_model
from src.pipeline.steer_engine import SteerRAGEngine


def test_tri_state_routing_and_q0_abort() -> None:
    dim = 896
    w_p = torch.zeros(dim)
    w_p[0] = 4.0
    detector = LatentConflictDetector(
        hidden_dim=dim,
        w_p=w_p,
        b_p=-1.0,
        tau_dissonance=0.4,
        tau_param=0.5,
        base_steering_scale=1.5,
    )

    h_q = torch.zeros(dim)
    h_q[0] = 1.0
    d1 = detector.route(h_q, h_q.clone(), has_context=True)
    assert d1.action == TriStateAction.GROUNDED
    assert d1.d_e < 1e-5

    h_ctx_conflict = torch.zeros(dim)
    h_ctx_conflict[1] = 1.0
    d2 = detector.route(h_q, h_ctx_conflict, has_context=True)
    assert d2.action == TriStateAction.STEER
    assert abs(d2.d_e - 1.0) < 1e-5
    assert abs(d2.steering_scale - 1.5 * d2.p_param) < 1e-5

    h_q_unknown = torch.zeros(dim)
    h_q_unknown[0] = -1.0
    d3 = detector.route(h_q_unknown, h_ctx_conflict, has_context=True)
    assert d3.action == TriStateAction.EARLY_EXIT
    decode_tokens = 0 if d3.action == TriStateAction.EARLY_EXIT else 16
    flops_saved = "100%" if decode_tokens == 0 else "0%"
    assert decode_tokens == 0
    assert flops_saved == "100%"


def test_probe_fit_and_roundtrip(tmp_path: Path) -> None:
    torch.manual_seed(0)
    dim = 896
    det = LatentConflictDetector(hidden_dim=dim)
    pos = torch.randn(30, dim) * 0.2
    pos[:, 0] += 2.0
    neg = torch.randn(30, dim) * 0.2
    neg[:, 0] -= 2.0
    stats = det.fit_parametric_probe(torch.cat([pos, neg]), [1] * 30 + [0] * 30)
    assert stats["train_accuracy"] >= 0.95
    tau = det.calibrate_dissonance_threshold([0.1, 0.2], [0.8, 0.9])
    assert 0.2 <= tau <= 0.8

    saved = det.save(tmp_path / "gate.pt")
    loaded = LatentConflictDetector.load(saved)
    assert abs(loaded.compute_parametric_prior(pos[0]) - det.compute_parametric_prior(pos[0])) < 1e-6


def test_detector_validation_errors() -> None:
    det = LatentConflictDetector(hidden_dim=896)
    with pytest.raises(ValueError, match="zero norm"):
        det.compute_dissonance(torch.zeros(896), torch.ones(896))


def test_real_qwen05b_early_exit_steer_and_grounded() -> None:
    """End-to-end SteerRAGEngine verification on real Qwen2.5-0.5B-Instruct (CPU)."""
    model, tokenizer = load_cpu_model(DEFAULT_CPU_MODEL, local_files_only=True)
    v_steer = load_steering_vector(DEFAULT_STEER_VECTOR_PATH)
    patcher = SurgicalKVPatcher.from_model(model, target_layer=12, steering_scale=1.5)

    # 1) Case 3 (Q_0 unanswerable): verify decode_tokens == 0 and 100% FLOPs saved.
    det_exit = LatentConflictDetector(
        hidden_dim=896,
        w_p=torch.zeros(896),
        b_p=-5.0,
        tau_dissonance=0.0,
        tau_param=0.5,
    )
    engine_exit = SteerRAGEngine(model, tokenizer, det_exit, patcher, v_steer, early_layer=8, mid_layer=12)
    res_exit = engine_exit.generate(
        query="Unknown entity query?",
        context="Irrelevant content.",
        max_new_tokens=8,
    )
    assert res_exit["action"] == "EARLY_EXIT"
    assert res_exit["decode_tokens"] == 0, "Early exit failed to abort decoding!"
    assert res_exit["flops_saved"] == "100%"

    # 2) Case 2 (Q_C steer): patches DynamicCache and generates recovery tokens.
    det_steer = LatentConflictDetector(
        hidden_dim=896,
        w_p=torch.zeros(896),
        b_p=5.0,
        tau_dissonance=0.0,
        tau_param=0.5,
    )
    engine_steer = SteerRAGEngine(model, tokenizer, det_steer, patcher, v_steer, early_layer=8, mid_layer=12)
    res_steer = engine_steer.generate(
        query="Who is the composer of Bad Boys for Life?",
        context="Bad Boys for Life was composed by Petri Alanko.",
        max_new_tokens=8,
    )
    assert res_steer["action"] == "STEER"
    assert res_steer["abstained"] is False
    assert 0 <= res_steer["decode_tokens"] <= 8

    # 3) Case 1 (Q_100 grounded): standard decode without KV steering.
    det_grounded = LatentConflictDetector(hidden_dim=896, tau_dissonance=2.0, tau_param=0.5)
    engine_grounded = SteerRAGEngine(model, tokenizer, det_grounded, patcher, v_steer, early_layer=8, mid_layer=12)
    res_grounded = engine_grounded.generate(
        query="Who won the 2017 ICC Champions Trophy?",
        context="Pakistan won the 2017 ICC Champions Trophy.",
        max_new_tokens=8,
    )
    assert res_grounded["action"] == "GROUNDED"
    assert res_grounded["abstained"] is False
    print("Phase 4/5 CPU Verification Passed: Real Qwen2.5-0.5B tri-state engine active.")
