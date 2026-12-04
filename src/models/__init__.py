"""Model loading and latent prefill hook utilities for STEER-RAG."""

from src.models.hooks import LatentHookManager
from src.models.loader import get_vram_usage_gb, load_quantized_model

__all__ = [
    "LatentHookManager",
    "get_vram_usage_gb",
    "load_quantized_model",
]
