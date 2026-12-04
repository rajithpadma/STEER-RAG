"""Phase 3 Backward Verification (Non-GPU CPU): Surgical KV-Cache Patcher."""

from __future__ import annotations

import sys
from pathlib import Path

NON_GPU_ROOT = Path(__file__).resolve().parent.parent
if str(NON_GPU_ROOT) not in sys.path:
    sys.path.insert(0, str(NON_GPU_ROOT))

from src.env_setup import WORKSPACE_ROOT, configure_usb_environment

configure_usb_environment(WORKSPACE_ROOT)

import torch
from transformers import DynamicCache

from src.engine.kv_patcher import (
    SurgicalKVPatcher,
    get_cache_key_tensor,
    get_cache_value_tensor,
)
from src.engine.vector_builder import DEFAULT_STEER_VECTOR_PATH, load_steering_vector
from src.models.loader import DEFAULT_CPU_MODEL, load_cpu_model


def test_surgical_isolation() -> None:
    """Assert prefix, suffix, value cache, and other layers have 0.0 delta."""
    patcher = SurgicalKVPatcher(target_layer=0, steering_scale=1.5)
    cache = DynamicCache()

    k0 = torch.randn(1, 16, 50, 128)
    v0 = torch.randn(1, 16, 50, 128)
    k0_orig = k0.clone()
    v0_orig = v0.clone()
    cache.update(k0, v0, layer_idx=0)

    v_steer = torch.ones(16 * 128)
    t_s, t_e = 10, 30
    patched = patcher.patch_kv_cache(cache, context_start=t_s, context_end=t_e, v_steer=v_steer)

    k_patched = get_cache_key_tensor(patched, 0)
    assert torch.max(torch.abs(k_patched[:, :, :t_s, :] - k0_orig[:, :, :t_s, :])).item() == 0.0
    assert torch.max(torch.abs(k_patched[:, :, t_e:, :] - k0_orig[:, :, t_e:, :])).item() == 0.0
    assert torch.allclose(k_patched[:, :, t_s:t_e, :] - k0_orig[:, :, t_s:t_e, :], torch.full((1, 16, 20, 128), 1.5))
    assert torch.equal(get_cache_value_tensor(patched, 0), v0_orig)


def test_real_qwen05b_kv_patch_isolation() -> None:
    """Verify surgical KV-cache isolation using real Qwen2.5-0.5B-Instruct and v_steer_qwen05b.pt."""
    model, tokenizer = load_cpu_model(DEFAULT_CPU_MODEL, local_files_only=True)
    v_steer = load_steering_vector(DEFAULT_STEER_VECTOR_PATH)

    enc = tokenizer("System: QA\nContext: Oslo is the capital of Norway.\nQuestion: Capital?", return_tensors="pt")
    cache = DynamicCache()
    with torch.no_grad():
        _ = model(**enc, cache=cache, use_cache=True)

    mid_layer = model.config.num_hidden_layers // 2  # 12
    patcher = SurgicalKVPatcher.from_model(model, target_layer=mid_layer, steering_scale=1.5)

    seq_len = int(enc["input_ids"].shape[1])
    t_s, t_e = 4, min(12, seq_len - 2)
    k_before = get_cache_key_tensor(cache, mid_layer).clone()
    v_before = get_cache_value_tensor(cache, mid_layer).clone()
    k_other_before = get_cache_key_tensor(cache, mid_layer - 1).clone()

    patched = patcher.patch_kv_cache(cache, context_start=t_s, context_end=t_e, v_steer=v_steer)
    k_after = get_cache_key_tensor(patched, mid_layer)

    assert torch.max(torch.abs(k_after[:, :, :t_s, :] - k_before[:, :, :t_s, :])).item() == 0.0
    assert torch.max(torch.abs(k_after[:, :, t_e:, :] - k_before[:, :, t_e:, :])).item() == 0.0
    assert torch.any(k_after[:, :, t_s:t_e, :] != k_before[:, :, t_s:t_e, :])
    assert torch.equal(get_cache_value_tensor(patched, mid_layer), v_before)
    assert torch.equal(get_cache_key_tensor(patched, mid_layer - 1), k_other_before)
    print("Phase 3 CPU Verification Passed: Real Qwen2.5-0.5B DynamicCache isolated cleanly.")


if __name__ == "__main__":
    test_surgical_isolation()
    test_real_qwen05b_kv_patch_isolation()
