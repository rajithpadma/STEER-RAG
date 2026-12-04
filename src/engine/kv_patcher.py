"""Surgical KV-Cache Patcher for STEER-RAG (SurgiKV).

Modifies Hugging Face ``DynamicCache`` key states strictly within the context
token slice ``[context_start:context_end]`` at mid-layer ``L/2`` while keeping
system prompt keys, query keys, value caches, and all other layers untouched.
Supports both ``transformers`` 5.x (``cache.layers[i].keys``) and 4.x
(``cache.key_cache[i]``), as well as GQA projection via layer ``k_proj``.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn


def get_cache_key_tensor(cache: Any, layer_idx: int) -> torch.Tensor:
    """Retrieve the key tensor for ``layer_idx`` across DynamicCache versions."""
    if hasattr(cache, "layers"):
        if not (0 <= layer_idx < len(cache.layers)):
            raise IndexError(f"target_layer={layer_idx} out of cache range [0, {len(cache.layers)}).")
        layer = cache.layers[layer_idx]
        if not getattr(layer, "is_initialized", True) or getattr(layer, "keys", None) is None:
            raise ValueError(f"DynamicCache layer {layer_idx} has not been initialized.")
        return layer.keys
    if hasattr(cache, "key_cache"):
        if not (0 <= layer_idx < len(cache.key_cache)):
            raise IndexError(
                f"target_layer={layer_idx} out of key_cache range [0, {len(cache.key_cache)})."
            )
        return cache.key_cache[layer_idx]
    raise TypeError(f"Unsupported KV cache type: {type(cache).__name__}")


def get_cache_value_tensor(cache: Any, layer_idx: int) -> torch.Tensor:
    """Retrieve the value tensor for ``layer_idx`` across DynamicCache versions."""
    if hasattr(cache, "layers"):
        if not (0 <= layer_idx < len(cache.layers)):
            raise IndexError(f"target_layer={layer_idx} out of cache range [0, {len(cache.layers)}).")
        layer = cache.layers[layer_idx]
        if not getattr(layer, "is_initialized", True) or getattr(layer, "values", None) is None:
            raise ValueError(f"DynamicCache layer {layer_idx} values are uninitialized.")
        return layer.values
    if hasattr(cache, "value_cache"):
        if not (0 <= layer_idx < len(cache.value_cache)):
            raise IndexError(
                f"target_layer={layer_idx} out of value_cache range [0, {len(cache.value_cache)})."
            )
        return cache.value_cache[layer_idx]
    raise TypeError(f"Unsupported KV cache type: {type(cache).__name__}")


def _set_cache_key_tensor(cache: Any, layer_idx: int, new_keys: torch.Tensor) -> None:
    """Update the key tensor reference for ``layer_idx`` in-place."""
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
        target_layer: int = 18,
        steering_scale: float = 4.5,
        *,
        k_proj: nn.Module | None = None,
        normalize_projected: bool = True,
    ) -> None:
        """Initialize the surgical KV-cache patcher.

        Args:
            target_layer: Decoder layer index ``L/2`` whose key cache is patched.
            steering_scale: Default scaling factor ``lambda`` applied to ``v_steer``.
            k_proj: Optional ``self_attn.k_proj`` module used to project a
                hidden-space steering vector (e.g. dim 2048) into GQA key space
                (e.g. ``2 * 128 = 256`` for Qwen2.5-3B-Instruct).
            normalize_projected: When projecting from hidden space via ``k_proj``,
                unit-normalizes the projected KV vector so ``steering_scale`` has
                consistent magnitude across layers and models.
        """
        if target_layer < 0:
            raise ValueError(f"target_layer must be non-negative, got {target_layer}.")
        self.target_layer = int(target_layer)
        self.steering_scale = float(steering_scale)
        self.k_proj = k_proj
        self.normalize_projected = bool(normalize_projected)

    @classmethod
    def from_model(
        cls,
        model: nn.Module,
        target_layer: int | None = None,
        steering_scale: float = 4.5,
        *,
        normalize_projected: bool = True,
    ) -> "SurgicalKVPatcher":
        """Construct a patcher wired directly to ``model``'s mid-layer ``k_proj``."""
        from src.models.hooks import resolve_decoder_layers

        layers = resolve_decoder_layers(model)
        resolved_layer = (len(layers) // 2) if target_layer is None else int(target_layer)
        if not (0 <= resolved_layer < len(layers)):
            raise ValueError(f"target_layer={resolved_layer} out of bounds [0, {len(layers)}).")
        layer_mod = layers[resolved_layer]
        k_proj = getattr(getattr(layer_mod, "self_attn", None), "k_proj", None)
        return cls(
            target_layer=resolved_layer,
            steering_scale=steering_scale,
            k_proj=k_proj,
            normalize_projected=normalize_projected,
        )

    def _align_vector_to_kv_space(
        self,
        v_steer: torch.Tensor,
        num_kv_heads: int,
        head_dim: int,
        device: torch.device,
        dtype: torch.dtype,
        k_proj: nn.Module | None = None,
    ) -> torch.Tensor:
        """Map ``v_steer`` to shape ``[1, num_kv_heads, 1, head_dim]``."""
        if not isinstance(v_steer, torch.Tensor):
            raise TypeError(f"v_steer must be a torch.Tensor, got {type(v_steer).__name__}.")
        if v_steer.numel() == 0 or not torch.isfinite(v_steer).all():
            raise ValueError("v_steer must be non-empty and finite.")

        kv_dim = num_kv_heads * head_dim
        if v_steer.shape == (num_kv_heads, head_dim) or v_steer.numel() == kv_dim:
            vec = v_steer.detach().to(device=device, dtype=dtype).reshape(1, num_kv_heads, 1, head_dim)
            return vec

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
                raise ValueError(
                    f"k_proj output size {projected.numel()} does not match num_kv_heads*head_dim={kv_dim}."
                )
            proj_float = projected.float()
            if self.normalize_projected:
                norm = float(torch.linalg.norm(proj_float).item())
                if norm > 1e-8:
                    proj_float = proj_float / norm
            return proj_float.to(device=device, dtype=dtype).reshape(1, num_kv_heads, 1, head_dim)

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
            f"Cannot align v_steer shape {tuple(v_steer.shape)} to KV cache shape "
            f"(num_kv_heads={num_kv_heads}, head_dim={head_dim}) without a compatible k_proj."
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
        """Apply in-place surgical steering to ``cache`` strictly over ``[context_start:context_end]``.

        Returns the patched ``DynamicCache`` instance.
        """
        scale = self.steering_scale if steering_scale is None else float(steering_scale)
        if not torch.isfinite(torch.tensor(scale)):
            raise ValueError(f"steering_scale must be finite, got {scale}.")

        k_mid = get_cache_key_tensor(cache, self.target_layer)
        if k_mid.ndim != 4:
            raise ValueError(f"Expected 4D key tensor [B, H_kv, S, D], got {tuple(k_mid.shape)}.")

        _, num_kv_heads, seq_len, head_dim = k_mid.shape
        t_s = int(context_start)
        t_e = int(context_end)
        if t_s < 0 or t_e > seq_len or t_s >= t_e:
            raise ValueError(
                f"Invalid context token slice [{t_s}:{t_e}] for cache seq_len={seq_len}."
            )

        delta_kv = self._align_vector_to_kv_space(
            v_steer=v_steer,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            device=k_mid.device,
            dtype=k_mid.dtype,
            k_proj=k_proj,
        )

        # Work on a contiguous tensor copy and mutate ONLY [:, :, t_s:t_e, :].
        updated = k_mid.clone()
        updated[:, :, t_s:t_e, :] = updated[:, :, t_s:t_e, :] + (scale * delta_kv)
        _set_cache_key_tensor(cache, self.target_layer, updated)
        return cache
