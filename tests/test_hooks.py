"""Phase 1 Backward Verification: 4-bit NF4 Loader & Prefill Hook Engine."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.env_setup import assert_zero_c_drive_env, configure_usb_environment

configure_usb_environment(PROJECT_ROOT)

import pytest
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM, Qwen3Config, Qwen3ForCausalLM

from src.models.hooks import LatentHookManager
from src.models.loader import get_vram_usage_gb, load_quantized_model


def test_hooks_prefill_only_and_zero_decode_leak() -> None:
    """Verify hooks capture prefill shapes, skip decode steps, and detach cleanly."""
    assert_zero_c_drive_env(PROJECT_ROOT)
    cfg = Qwen2Config(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=36,
        num_attention_heads=4,
        num_key_value_heads=2,
    )
    model = Qwen2ForCausalLM(cfg)
    model.eval()

    hook_mgr = LatentHookManager(model, early_layer=12, mid_layer=18)
    hook_mgr.set_token_spans(context_span=(2, 6), query_span=(6, 9))

    prefill_ids = torch.randint(0, cfg.vocab_size, (1, 10))
    with torch.no_grad():
        prefill_out = model(input_ids=prefill_ids, use_cache=True)

    assert "early_hidden" in hook_mgr.captured_states, "Early layer hook failed to capture!"
    assert "mid_hidden" in hook_mgr.captured_states, "Mid layer hook failed to capture!"
    assert hook_mgr.captured_states["early_hidden"].shape == (1, 10, cfg.hidden_size)
    assert hook_mgr.captured_states["mid_hidden"].shape == (1, 10, cfg.hidden_size)
    assert hook_mgr.prefill_calls == 1
    assert "alpha" in hook_mgr.attn_attribution

    early_ref = hook_mgr.captured_states["early_hidden"].clone()
    mid_ref = hook_mgr.captured_states["mid_hidden"].clone()

    # Simulate decoding step (seq_len == 1) with prefill cache.
    decode_id = torch.randint(0, cfg.vocab_size, (1, 1))
    with torch.no_grad():
        _ = model(input_ids=decode_id, cache=prefill_out.past_key_values, use_cache=True)

    assert hook_mgr.decode_skipped_calls == 1
    assert torch.equal(hook_mgr.captured_states["early_hidden"], early_ref), (
        "Hook leaked/overwrote early_hidden during decode!"
    )
    assert torch.equal(hook_mgr.captured_states["mid_hidden"], mid_ref), (
        "Hook leaked/overwrote mid_hidden during decode!"
    )
    assert not hook_mgr.captured_states["mid_hidden"].requires_grad

    hook_mgr.remove()
    assert len(hook_mgr._handles) == 0


def test_qwen3_qnorm_and_attention_pooled_ctx() -> None:
    """Verify Qwen3 q_norm/k_norm attention hook and attention-weighted context pooling."""
    cfg = Qwen3Config(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=6,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
    )
    model = Qwen3ForCausalLM(cfg)
    model.eval()

    hook_mgr = LatentHookManager(model, early_layer=2, mid_layer=3, track_attention=True)
    ctx_span = (2, 7)
    q_span = (7, 10)
    hook_mgr.set_token_spans(context_span=ctx_span, query_span=q_span)

    ids = torch.randint(0, cfg.vocab_size, (1, 11))
    with torch.no_grad():
        _ = model(input_ids=ids, use_cache=False)

    assert "alpha" in hook_mgr.attn_attribution
    assert hook_mgr.ctx_token_weights is not None
    assert int(hook_mgr.ctx_token_weights.numel()) == (ctx_span[1] - ctx_span[0])
    assert abs(float(hook_mgr.ctx_token_weights.sum().item()) - 1.0) < 1e-4

    h_q, h_ctx_attn = hook_mgr.get_states(
        query_pos=9,
        context_pos=10,
        query_span=q_span,
        context_span=ctx_span,
        pool_context_with_attention=True,
    )
    _, h_ctx_last = hook_mgr.get_states(
        query_pos=9,
        context_pos=10,
        query_span=q_span,
        context_span=ctx_span,
        pool_context_with_attention=False,
    )
    assert h_q.shape == (cfg.hidden_size,)
    assert h_ctx_attn.shape == (cfg.hidden_size,)
    assert not torch.allclose(h_ctx_attn, h_ctx_last)
    hook_mgr.remove()


def test_loader_error_handling_without_cuda() -> None:
    """Verify loader validates inputs and errors unambiguously without CUDA."""
    with pytest.raises(ValueError, match="non-empty string"):
        load_quantized_model("")
    with pytest.raises(ValueError, match="Unsupported attn_implementation"):
        load_quantized_model("Qwen/Qwen2.5-3B-Instruct", attn_implementation="invalid")
    if not torch.cuda.is_available():
        with pytest.raises(RuntimeError, match="CUDA GPU is required"):
            load_quantized_model("Qwen/Qwen2.5-3B-Instruct")


def test_hooks() -> None:
    """Full GPU NF4 backward check matching STEER_RAG_MASTER_EXECUTION_SPEC.md."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA GPU required for 4-bit NF4 VRAM < 3.0 GB backward verification.")

    torch.cuda.reset_peak_memory_stats()
    model, tokenizer = load_quantized_model("Qwen/Qwen2.5-3B-Instruct")
    hook_mgr = LatentHookManager(model, early_layer=12, mid_layer=18)

    inputs = tokenizer("Hello World", return_tensors="pt").to(model.device)
    with torch.no_grad():
        out = model(**inputs, use_cache=True)

    assert "early_hidden" in hook_mgr.captured_states, "Early layer hook failed to capture!"
    assert "mid_hidden" in hook_mgr.captured_states, "Mid layer hook failed to capture!"
    assert hook_mgr.captured_states["early_hidden"].shape[-1] == model.config.hidden_size
    assert hook_mgr.captured_states["mid_hidden"].shape[-1] == model.config.hidden_size
    assert hook_mgr.captured_states["mid_hidden"].device.type == "cpu"

    early_snap = hook_mgr.captured_states["early_hidden"].clone()
    mid_snap = hook_mgr.captured_states["mid_hidden"].clone()

    # Decode step (1 token) must not mutate hook state or leak CUDA memory.
    next_tok = out.logits[:, -1:, :].argmax(dim=-1)
    vram_before_decode = get_vram_usage_gb()["allocated_gb"]
    with torch.no_grad():
        _ = model(input_ids=next_tok, cache=out.past_key_values, use_cache=True)
    vram_after_decode = get_vram_usage_gb()["allocated_gb"]

    assert hook_mgr.decode_skipped_calls == 1
    assert torch.equal(hook_mgr.captured_states["early_hidden"], early_snap)
    assert torch.equal(hook_mgr.captured_states["mid_hidden"], mid_snap)
    assert (vram_after_decode - vram_before_decode) < 0.05

    vram_stats = get_vram_usage_gb()
    assert vram_stats["max_allocated_gb"] < 3.0, (
        f"Peak VRAM {vram_stats['max_allocated_gb']:.2f} GB exceeded 3.0 GB budget!"
    )

    hook_mgr.remove()
    print(
        f"Phase 1 Verification Passed: Hooks capture correct tensor dimensions; "
        f"peak VRAM = {vram_stats['max_allocated_gb']:.2f} GB (< 3.0 GB)."
    )


if __name__ == "__main__":
    test_hooks_prefill_only_and_zero_decode_leak()
    if torch.cuda.is_available():
        test_hooks()
    else:
        print("Phase 1 CPU unit check passed; CUDA NF4 VRAM test deferred to GPU laptop.")
