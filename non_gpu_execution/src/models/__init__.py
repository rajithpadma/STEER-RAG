"""CPU model loading and latent prefill hook utilities for non_gpu_execution."""

from src.models.hooks import LatentHookManager, resolve_decoder_layers
from src.models.loader import DEFAULT_CPU_MODEL, get_ram_usage_gb, load_cpu_model

__all__ = [
    "DEFAULT_CPU_MODEL",
    "LatentHookManager",
    "get_ram_usage_gb",
    "load_cpu_model",
    "resolve_decoder_layers",
]
