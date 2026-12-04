"""Phase 3 Backward Verification: Surgical KV-Cache Patcher Isolation."""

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
import torch.nn as nn
from transformers import DynamicCache

from src.engine.kv_patcher import (
    SurgicalKVPatcher,
    get_cache_key_tensor,
    get_cache_value_tensor,
)


def test_surgical_isolation() -> None:
    """Verify prefix (system prompt), suffix (query), values, and other layers stay 0.0 delta."""
    patcher = SurgicalKVPatcher(target_layer=0, steering_scale=1.5)
    cache = DynamicCache()

    # Layer 0 (target) and Layer 1 (control) mock key/value tensors: [1, 16, 50, 128]
    torch.manual_seed(0)
    k0 = torch.randn(1, 16, 50, 128)
    v0 = torch.randn(1, 16, 50, 128)
    k1 = torch.randn(1, 16, 50, 128)
    v1 = torch.randn(1, 16, 50, 128)

    k0_orig = k0.clone()
    v0_orig = v0.clone()
    k1_orig = k1.clone()
    v1_orig = v1.clone()

    cache.update(k0, v0, layer_idx=0)
    cache.update(k1, v1, layer_idx=1)

    v_steer = torch.ones(16 * 128)
    t_s, t_e = 10, 30

    patched = patcher.patch_kv_cache(cache, context_start=t_s, context_end=t_e, v_steer=v_steer)
    k_patched = get_cache_key_tensor(patched, 0)
    v_patched = get_cache_value_tensor(patched, 0)
    k1_after = get_cache_key_tensor(patched, 1)
    v1_after = get_cache_value_tensor(patched, 1)

    prefix_delta = torch.max(torch.abs(k_patched[:, :, :t_s, :] - k0_orig[:, :, :t_s, :])).item()
    suffix_delta = torch.max(torch.abs(k_patched[:, :, t_e:, :] - k0_orig[:, :, t_e:, :])).item()
    ctx_delta = k_patched[:, :, t_s:t_e, :] - k0_orig[:, :, t_s:t_e, :]

    assert prefix_delta == 0.0, f"CRITICAL LEAK: System/prefix delta = {prefix_delta}"
    assert suffix_delta == 0.0, f"CRITICAL LEAK: Query/suffix delta = {suffix_delta}"
    assert torch.allclose(ctx_delta, torch.full_like(ctx_delta, 1.5), atol=1e-6)
    assert torch.equal(v_patched, v0_orig), "CRITICAL LEAK: Value states were modified!"
    assert torch.equal(k1_after, k1_orig), "CRITICAL LEAK: Non-target layer keys were modified!"
    assert torch.equal(v1_after, v1_orig), "CRITICAL LEAK: Non-target layer values were modified!"
    print("Phase 3 Verification Passed: Surgical isolation strictly confined to context slice.")


def test_gqa_projection_isolation_qwen3b_shape() -> None:
    """Verify hidden-dim (2048) steering vector projects cleanly to Qwen2.5-3B GQA KV (2x128)."""
    k_proj = nn.Linear(2048, 2 * 128, bias=True)
    patcher = SurgicalKVPatcher(target_layer=18, steering_scale=2.0, k_proj=k_proj)

    cache = DynamicCache()
    for layer_idx in range(19):
        cache.update(torch.zeros(1, 2, 40, 128), torch.zeros(1, 2, 40, 128), layer_idx=layer_idx)

    v_steer = torch.randn(2048)
    v_steer = v_steer / torch.linalg.norm(v_steer)
    t_s, t_e = 5, 25

    patched = patcher.patch_kv_cache(cache, context_start=t_s, context_end=t_e, v_steer=v_steer)
    k_mid = get_cache_key_tensor(patched, 18)
    assert torch.all(k_mid[:, :, :t_s, :] == 0.0)
    assert torch.all(k_mid[:, :, t_e:, :] == 0.0)
    assert torch.any(k_mid[:, :, t_s:t_e, :] != 0.0)
    token_delta_norm = float(torch.linalg.norm(k_mid[0, :, t_s, :].reshape(-1)).item())
    assert abs(token_delta_norm - 2.0) < 1e-4


def test_gqa_projection_qwen3_4b_shape() -> None:
    """Verify hidden-dim (2560) steering vector projects cleanly to Qwen3-4B GQA KV (8x128)."""
    k_proj = nn.Linear(2560, 8 * 128, bias=False)
    patcher = SurgicalKVPatcher(target_layer=18, steering_scale=4.5, k_proj=k_proj)

    cache = DynamicCache()
    for layer_idx in range(19):
        cache.update(torch.zeros(1, 8, 24, 128), torch.zeros(1, 8, 24, 128), layer_idx=layer_idx)

    v_steer = torch.randn(2560)
    v_steer = v_steer / torch.linalg.norm(v_steer)
    patched = patcher.patch_kv_cache(cache, context_start=4, context_end=16, v_steer=v_steer)
    k_mid = get_cache_key_tensor(patched, 18)
    assert torch.all(k_mid[:, :, :4, :] == 0.0)
    assert torch.all(k_mid[:, :, 16:, :] == 0.0)
    token_delta_norm = float(torch.linalg.norm(k_mid[0, :, 4, :].reshape(-1)).item())
    assert abs(token_delta_norm - 4.5) < 1e-4


def test_invalid_slice_raises() -> None:
    """Ensure empty or out-of-bounds context slices fail unambiguously."""
    patcher = SurgicalKVPatcher(target_layer=0, steering_scale=1.0)
    cache = DynamicCache()
    cache.update(torch.zeros(1, 2, 10, 128), torch.zeros(1, 2, 10, 128), layer_idx=0)
    v_steer = torch.ones(256)

    with pytest.raises(ValueError, match="Invalid context token slice"):
        patcher.patch_kv_cache(cache, context_start=5, context_end=5, v_steer=v_steer)
    with pytest.raises(ValueError, match="Invalid context token slice"):
        patcher.patch_kv_cache(cache, context_start=2, context_end=15, v_steer=v_steer)


if __name__ == "__main__":
    test_surgical_isolation()
    test_gqa_projection_isolation_qwen3b_shape()
