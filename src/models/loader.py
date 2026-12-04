"""4-bit NF4 model loader with strict Zero C-Drive cache isolation."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from src.env_setup import assert_zero_c_drive_env, configure_usb_environment

configure_usb_environment()

import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    PreTrainedModel,
    PreTrainedTokenizerBase,
)

DEFAULT_MODEL_NAME = "Qwen/Qwen3-4B-Instruct-2507"
SUPPORTED_QUANT_MODES = ("4bit", "8bit", "bf16")


def model_artifact_slug(model_name: str) -> str:
    """Return a concise filesystem-safe slug for per-backbone artifact paths."""
    lowered = model_name.strip().lower()
    if "qwen2.5-3b" in lowered:
        return "qwen3b"
    if "qwen3-4b" in lowered:
        return "qwen3_4b"
    tail = lowered.rsplit("/", 1)[-1]
    cleaned = "".join(ch if ch.isalnum() else "_" for ch in tail).strip("_")
    return cleaned or "model"


def get_vram_usage_gb(device: int | torch.device = 0) -> dict[str, float]:
    """Return CUDA memory allocation metrics in gigabytes (GiB).

    Args:
        device: CUDA device index or ``torch.device``.

    Returns:
        Dictionary with ``allocated_gb``, ``reserved_gb``, and ``max_allocated_gb``.

    Raises:
        RuntimeError: If CUDA is not available.
    """
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; cannot measure GPU VRAM usage.")
    gib = float(1024 ** 3)
    return {
        "allocated_gb": torch.cuda.memory_allocated(device) / gib,
        "reserved_gb": torch.cuda.memory_reserved(device) / gib,
        "max_allocated_gb": torch.cuda.max_memory_allocated(device) / gib,
    }


def load_quantized_model(
    model_name: str = DEFAULT_MODEL_NAME,
    *,
    cache_dir: str | Path | None = None,
    compute_dtype: torch.dtype | None = None,
    attn_implementation: str = "sdpa",
    device_map: str | dict[str, Any] | None = None,
    local_files_only: bool = False,
    quantization_mode: str = "4bit",
) -> tuple[PreTrainedModel, PreTrainedTokenizerBase]:
    """Load an instruction-tuned causal LM (4-bit NF4, 8-bit, or BF16/FP16).

    Args:
        model_name: Hugging Face repository ID or local model directory.
        cache_dir: Optional override for Hugging Face hub cache inside project root.
        compute_dtype: Compute dtype for computation / dequantization. Defaults to
            ``torch.bfloat16`` on Ampere+ GPUs and ``torch.float16`` otherwise.
        attn_implementation: Attention kernel implementation (``"sdpa"`` or ``"eager"``).
        device_map: Hugging Face ``device_map``. Defaults to ``{"": 0}`` to keep
            model weights on the primary GPU without CPU spillover. Pass ``"auto"``
            for multi-GPU large backbones (14B–70B).
        local_files_only: Whether to forbid network access when loading from cache.
        quantization_mode: One of ``"4bit"`` (default NF4), ``"8bit"``, or ``"bf16"``
            for unconstrained full/half precision.

    Returns:
        Tuple of ``(loaded_model, tokenizer)``.

    Raises:
        ValueError: If ``model_name``, ``attn_implementation``, or ``quantization_mode``
            is invalid.
        RuntimeError: If CUDA is unavailable, Zero C-Drive checks fail, or
            model loading fails.
    """
    if not isinstance(model_name, str) or not model_name.strip():
        raise ValueError("model_name must be a non-empty string.")
    if attn_implementation not in {"sdpa", "eager", "flash_attention_2"}:
        raise ValueError(
            f"Unsupported attn_implementation {attn_implementation!r}; "
            "expected one of 'sdpa', 'eager', 'flash_attention_2'."
        )
    if quantization_mode not in SUPPORTED_QUANT_MODES:
        raise ValueError(
            f"Unsupported quantization_mode {quantization_mode!r}; "
            f"expected one of {SUPPORTED_QUANT_MODES}."
        )

    project_root = configure_usb_environment()
    assert_zero_c_drive_env(project_root)

    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA GPU is required for 4-bit NF4 bitsandbytes quantization. "
            "No NVIDIA CUDA device was detected in this environment."
        )

    if quantization_mode in {"4bit", "8bit"}:
        try:
            import bitsandbytes as bnb  # noqa: F401
        except ImportError as exc:
            raise RuntimeError(
                "bitsandbytes is required for 4-bit/8-bit loading but is not installed in venv."
            ) from exc

    resolved_cache = (
        Path(cache_dir).resolve()
        if cache_dir is not None
        else (project_root / ".cache" / "huggingface" / "hub")
    )
    resolved_cache.mkdir(parents=True, exist_ok=True)

    if compute_dtype is None:
        compute_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16

    bnb_config: BitsAndBytesConfig | None = None
    if quantization_mode == "4bit":
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=compute_dtype,
        )
    elif quantization_mode == "8bit":
        bnb_config = BitsAndBytesConfig(load_in_8bit=True)

    tokenizer = AutoTokenizer.from_pretrained(
        model_name,
        cache_dir=str(resolved_cache),
        local_files_only=local_files_only,
    )
    if tokenizer.pad_token_id is None:
        if tokenizer.eos_token is None:
            raise RuntimeError(f"Tokenizer for {model_name!r} has neither pad_token nor eos_token.")
        tokenizer.pad_token = tokenizer.eos_token

    target_device_map: str | dict[str, Any] = {"": 0} if device_map is None else device_map

    load_kwargs: dict[str, Any] = {
        "dtype": compute_dtype,
        "device_map": target_device_map,
        "attn_implementation": attn_implementation,
        "cache_dir": str(resolved_cache),
        "low_cpu_mem_usage": True,
        "local_files_only": local_files_only,
    }
    if bnb_config is not None:
        load_kwargs["quantization_config"] = bnb_config

    model = AutoModelForCausalLM.from_pretrained(model_name, **load_kwargs)
    model.eval()
    for param in model.parameters():
        param.requires_grad_(False)

    first_device = next(model.parameters()).device
    if first_device.type != "cuda":
        raise RuntimeError(
            f"Expected model on CUDA device, got {first_device}."
        )
    if quantization_mode == "4bit" and not getattr(model, "is_loaded_in_4bit", False):
        raise RuntimeError("Model failed 4-bit quantization verification (is_loaded_in_4bit=False).")

    return model, tokenizer
