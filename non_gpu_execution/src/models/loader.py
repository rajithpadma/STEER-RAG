"""Memory-bounded CPU loader for Qwen2.5-0.5B-Instruct (non-dedicated-GPU systems)."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import psutil

from src.env_setup import WORKSPACE_ROOT, assert_zero_c_drive_env, configure_usb_environment

configure_usb_environment()

import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    PreTrainedModel,
    PreTrainedTokenizerBase,
)

DEFAULT_CPU_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"


def get_ram_usage_gb() -> dict[str, float]:
    """Return current and peak process RSS memory footprint in GiB."""
    proc = psutil.Process(os.getpid())
    mem = proc.memory_info()
    gib = float(1024 ** 3)
    peak_bytes = getattr(mem, "peak_wset", mem.rss)
    return {
        "rss_gb": mem.rss / gib,
        "peak_rss_gb": peak_bytes / gib,
    }


def load_cpu_model(
    model_name: str = DEFAULT_CPU_MODEL,
    *,
    cache_dir: str | Path | None = None,
    dtype: torch.dtype = torch.bfloat16,
    quantize_int8: bool = False,
    attn_implementation: str = "sdpa",
    num_threads: int | None = None,
    local_files_only: bool = False,
) -> tuple[PreTrainedModel, PreTrainedTokenizerBase]:
    """Load a compact causal LM strictly on CPU within a < 3.0 GB RAM budget.

    Args:
        model_name: Hugging Face repo ID or local path (defaults to ``Qwen/Qwen2.5-0.5B-Instruct``).
        cache_dir: Optional hub cache directory inside ``WORKSPACE_ROOT``.
        dtype: Base tensor dtype on CPU (``torch.bfloat16`` keeps 0.5B weights ~1.0 GB).
        quantize_int8: If True, applies PyTorch dynamic ``qint8`` quantization to ``nn.Linear``
            layers for lower memory and int8 CPU acceleration (requires float32 base).
        attn_implementation: Attention implementation (``"sdpa"`` or ``"eager"``).
        num_threads: CPU worker threads (defaults to ``min(12, cpu_count)``).
        local_files_only: Whether to disallow network downloads.
    """
    if not isinstance(model_name, str) or not model_name.strip():
        raise ValueError("model_name must be a non-empty string.")
    if attn_implementation not in {"sdpa", "eager"}:
        raise ValueError(
            f"Unsupported attn_implementation {attn_implementation!r}; expected 'sdpa' or 'eager'."
        )

    ws_root = configure_usb_environment(WORKSPACE_ROOT)
    assert_zero_c_drive_env(ws_root)

    threads = num_threads if num_threads is not None else min(12, max(1, os.cpu_count() or 4))
    torch.set_num_threads(threads)

    resolved_cache = (
        Path(cache_dir).resolve()
        if cache_dir is not None
        else (ws_root / ".cache" / "huggingface" / "hub")
    )
    resolved_cache.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(
        model_name,
        cache_dir=str(resolved_cache),
        local_files_only=local_files_only,
    )
    if tokenizer.pad_token_id is None:
        if tokenizer.eos_token is None:
            raise RuntimeError(f"Tokenizer for {model_name!r} has neither pad_token nor eos_token.")
        tokenizer.pad_token = tokenizer.eos_token

    load_dtype = torch.float32 if quantize_int8 else dtype
    model: Any = AutoModelForCausalLM.from_pretrained(
        model_name,
        dtype=load_dtype,
        attn_implementation=attn_implementation,
        cache_dir=str(resolved_cache),
        low_cpu_mem_usage=True,
        local_files_only=local_files_only,
    )
    model.to("cpu")
    model.eval()
    for param in model.parameters():
        param.requires_grad_(False)

    if quantize_int8:
        model = torch.ao.quantization.quantize_dynamic(
            model,
            {torch.nn.Linear},
            dtype=torch.qint8,
        )

    return model, tokenizer
