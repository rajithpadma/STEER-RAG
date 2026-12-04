"""Surgical KV-Cache Patcher for non_gpu_execution (CPU STEER-RAG)."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn


def get_cache_key_tensor(cache: Any, layer_idx: int) -> torch.Tensor:
    if hasattr(cache, "layers"):
        if not (0 <= layer_idx < len(cache.layers)):
            raise IndexError(f"target_layer={layer_idx} out of cache range [0, {len(cache.layers)}).")
        layer = cache.layers[layer_idx]
        if not getattr(layer, "is_initialized", True) or getattr(layer, "keys", None) is None:
            raise ValueError(f"DynamicCache layer {layer_idx} has not been initialized.")
        return layer.keys
    if hasattr(cache, "key_cache"):
        return cache.key_cache[layer_idx]
    raise TypeError(f"Unsupported KV cache type: {type(cache).__name__}")


def get_cache_value_tensor(cache: Any, layer_idx: int) -> torch.Tensor:
    if hasattr(cache, "layers"):
        if not (0 <= layer_idx < len(cache.layers)):
            raise IndexError(f"target_layer={layer_idx} out of cache range [0, {len(cache.layers)}).")
        layer = cache.layers[layer_idx]
        if not getattr(layer, "is_initialized", True) or getattr(layer, "values", None) is None:
            raise ValueError(f"DynamicCache layer {layer_idx} values are uninitialized.")
        return layer.values
    if hasattr(cache, "value_cache"):
        return cache.value_cache[layer_idx]
    raise TypeError(f"Unsupported KV cache type: {type(cache).__name__}")


def _set_cache_key_tensor(cache: Any, layer_idx: int, new_keys: torch.Tensor) -> None:
    if hasattr(cache, "layers"):
        cache.layers[layer_idx].keys = new_keys
        return
    if hasattr(cache, "key_cache"):
        cache.key_cache[layer_idx] = new_keys
        return
    raise TypeError(f"Unsupported KV cache type: {type(cache).__name__}")


class SurgicalKVPatcher:
    """Injects ``v_steer`` strictly into ``key_states[:, :, t_start:t_end, :]``."""

    def __init__(
        self,
        target_layer: int = 12,
        steering_scale: float = 1.5,
        *,
        k_proj: nn.Module | None = None,
    ) -> None:
        if target_layer < 0:
            raise ValueError(f"target_layer must be non-negative, got {target_layer}.")
        self.target_layer = int(target_layer)
        self.steering_scale = float(steering_scale)
        self.k_proj = k_proj

    @classmethod
    def from_model(
        cls,
        model: nn.Module,
        target_layer: int | None = None,
        steering_scale: float = 1.5,
    ) -> "SurgicalKVPatcher":
        from src.models.hooks import resolve_decoder_layers

        layers = resolve_decoder_layers(model)
        resolved_layer = (len(layers) // 2) if target_layer is None else int(target_layer)
        if not (0 <= resolved_layer < len(layers)):
            raise ValueError(f"target_layer={resolved_layer} out of bounds [0, {len(layers)}).")
        k_proj = getattr(getattr(layers[resolved_layer], "self_attn", None), "k_proj", None)
        return cls(target_layer=resolved_layer, steering_scale=steering_scale, k_proj=k_proj)

    def _align_vector_to_kv_space(
        self,
        v_steer: torch.Tensor,
        num_kv_heads: int,
        head_dim: int,
        device: torch.device,
        dtype: torch.dtype,
        k_proj: nn.Module | None = None,
    ) -> torch.Tensor:
        if not isinstance(v_steer, torch.Tensor):
            raise TypeError(f"v_steer must be a torch.Tensor, got {type(v_steer).__name__}.")
        if v_steer.numel() == 0 or not torch.isfinite(v_steer).all():
            raise ValueError("v_steer must be non-empty and finite.")

        kv_dim = num_kv_heads * head_dim
        if v_steer.shape == (num_kv_heads, head_dim) or v_steer.numel() == kv_dim:
            return v_steer.detach().to(device=device, dtype=dtype).reshape(1, num_kv_heads, 1, head_dim)

        proj_mod = k_proj if k_proj is not None else self.k_proj
        if proj_mod is not None and v_steer.ndim == 1:
            with torch.no_grad():
                mod_param = next(proj_mod.parameters(), None)
                in_device = mod_param.device if mod_param is not None else device
                in_dtype = mod_param.dtype if (mod_param is not None and mod_param.is_floating_point()) else dtype
                v_in = v_steer.detach().to(device=in_device, dtype=in_dtype).unsqueeze(0)
                zeros = torch.zeros_like(v_in)
                projected = (proj_mod(v_in) - proj_mod(zeros)).squeeze(0)
            if projected.numel() != kv_dim:
                raise ValueError(f"k_proj output {projected.numel()} != {kv_dim}.")
            return projected.to(device=device, dtype=dtype).reshape(1, num_kv_heads, 1, head_dim)

        if v_steer.ndim == 1 and v_steer.numel() % kv_dim == 0:
            group_size = v_steer.numel() // kv_dim
            folded = (
                v_steer.detach()
                .to(device=device, dtype=dtype)
                .reshape(group_size, num_kv_heads, head_dim)
                .mean(dim=0)
            )
            return folded.reshape(1, num_kv_heads, 1, head_dim)

        raise ValueError(
            f"Cannot align v_steer shape {tuple(v_steer.shape)} to KV ({num_kv_heads}x{head_dim})."
        )

    @torch.no_grad()
    def patch_kv_cache(
        self,
        cache: Any,
        context_start: int,
        context_end: int,
        v_steer: torch.Tensor,
        *,
        steering_scale: float | None = None,
        k_proj: nn.Module | None = None,
    ) -> Any:
        scale = self.steering_scale if steering_scale is None else float(steering_scale)
        if not torch.isfinite(torch.tensor(scale)):
            raise ValueError(f"steering_scale must be finite, got {scale}.")

        k_mid = get_cache_key_tensor(cache, self.target_layer)
        if k_mid.ndim != 4:
            raise ValueError(f"Expected 4D key tensor, got {tuple(k_mid.shape)}.")

        _, num_kv_heads, seq_len, head_dim = k_mid.shape
        t_s = int(context_start)
        t_e = int(context_end)
        if t_s < 0 or t_e > seq_len or t_s >= t_e:
            raise ValueError(f"Invalid context token slice [{t_s}:{t_e}] for seq_len={seq_len}.")

        delta_kv = self._align_vector_to_kv_space(
            v_steer=v_steer,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            device=k_mid.device,
            dtype=k_mid.dtype,
            k_proj=k_proj,
        )

        updated = k_mid.clone()
        updated[:, :, t_s:t_e, :] = updated[:, :, t_s:t_e, :] + (scale * delta_kv)
        _set_cache_key_tensor(cache, self.target_layer, updated)
        return cache
