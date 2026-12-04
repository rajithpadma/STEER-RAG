"""Phase 1 Backward Verification (Non-GPU CPU): Qwen2.5-0.5B-Instruct Loader & Hooks."""

from __future__ import annotations

import sys
from pathlib import Path

NON_GPU_ROOT = Path(__file__).resolve().parent.parent
if str(NON_GPU_ROOT) not in sys.path:
    sys.path.insert(0, str(NON_GPU_ROOT))

from src.env_setup import WORKSPACE_ROOT, assert_zero_c_drive_env, configure_usb_environment

configure_usb_environment(WORKSPACE_ROOT)

import torch
from transformers import DynamicCache

from src.models.hooks import LatentHookManager
from src.models.loader import DEFAULT_CPU_MODEL, get_ram_usage_gb, load_cpu_model


def test_hooks_cpu_real_model() -> None:
    """Load real Qwen2.5-0.5B-Instruct on CPU, check L/3 & L/2 hooks, decode gating, and RAM < 3 GB."""
    assert_zero_c_drive_env(WORKSPACE_ROOT)
    model, tokenizer = load_cpu_model(DEFAULT_CPU_MODEL, local_files_only=True)

    num_layers = model.config.num_hidden_layers
    early_layer = num_layers // 3  # 8 for Qwen2.5-0.5B
    mid_layer = num_layers // 2    # 12 for Qwen2.5-0.5B

    hook_mgr = LatentHookManager(model, early_layer=early_layer, mid_layer=mid_layer)
    inputs = tokenizer("Hello World", return_tensors="pt")
    cache = DynamicCache()
    with torch.no_grad():
        out = model(**inputs, cache=cache, use_cache=True)

    assert "early_hidden" in hook_mgr.captured_states, "Early layer hook failed to capture!"
    assert "mid_hidden" in hook_mgr.captured_states, "Mid layer hook failed to capture!"
    assert hook_mgr.captured_states["early_hidden"].shape[-1] == model.config.hidden_size
    assert hook_mgr.captured_states["mid_hidden"].shape[-1] == model.config.hidden_size
    assert hook_mgr.prefill_calls == 1

    early_snap = hook_mgr.captured_states["early_hidden"].clone()
    mid_snap = hook_mgr.captured_states["mid_hidden"].clone()

    # Simulate 1-token autoregressive decode step; hook must NOT capture or leak.
    next_tok = out.logits[:, -1:, :].argmax(dim=-1)
    with torch.no_grad():
        _ = model(input_ids=next_tok, cache=cache, use_cache=True)

    assert hook_mgr.decode_skipped_calls == 1
    assert torch.equal(hook_mgr.captured_states["early_hidden"], early_snap)
    assert torch.equal(hook_mgr.captured_states["mid_hidden"], mid_snap)

    ram = get_ram_usage_gb()
    assert ram["rss_gb"] < 3.0, f"CPU process RSS {ram['rss_gb']:.2f} GB exceeded 3.0 GB budget!"

    hook_mgr.remove()
    assert len(hook_mgr._handles) == 0
    print(
        f"Phase 1 CPU Verification Passed: hidden_size={model.config.hidden_size}, "
        f"RSS={ram['rss_gb']:.2f} GB (< 3.0 GB)."
    )


if __name__ == "__main__":
    test_hooks_cpu_real_model()
