"""Prefill-only latent forward hook engine for non_gpu_execution (CPU STEER-RAG)."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn


def resolve_decoder_layers(model: nn.Module) -> nn.ModuleList:
    """Locate transformer decoder layers across Hugging Face causal LM architectures."""
    for chain in (("model", "layers"), ("transformer", "h"), ("gpt_neox", "layers"), ("layers",)):
        obj: Any = model
        found = True
        for attr in chain:
            if not hasattr(obj, attr):
                found = False
                break
            obj = getattr(obj, attr)
        if found and isinstance(obj, (nn.ModuleList, list, tuple)) and len(obj) > 0:
            return obj  # type: ignore[return-value]
    raise ValueError(f"Could not locate decoder layers on model of type {type(model).__name__}.")


def _extract_hidden_tensor(output: Any) -> torch.Tensor:
    if isinstance(output, torch.Tensor):
        return output
    if isinstance(output, (tuple, list)) and len(output) > 0 and isinstance(output[0], torch.Tensor):
        return output[0]
    raise TypeError(f"Unexpected decoder layer output type: {type(output).__name__}")


def _repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    if n_rep == 1:
        return hidden_states
    batch, n_kv, seq_len, head_dim = hidden_states.shape
    expanded = hidden_states[:, :, None, :, :].expand(batch, n_kv, n_rep, seq_len, head_dim)
    return expanded.reshape(batch, n_kv * n_rep, seq_len, head_dim)


class LatentHookManager:
    """Register prefill-only forward hooks on early (L/3) and mid (L/2) layers."""

    def __init__(
        self,
        model: nn.Module,
        early_layer: int | None = None,
        mid_layer: int | None = None,
        *,
        track_attention: bool = True,
    ) -> None:
        self.layers = resolve_decoder_layers(model)
        num_layers = len(self.layers)

        self.early_layer = (num_layers // 3) if early_layer is None else int(early_layer)
        self.mid_layer = (num_layers // 2) if mid_layer is None else int(mid_layer)
        if not (0 <= self.early_layer < num_layers):
            raise ValueError(f"early_layer={self.early_layer} out of bounds [0, {num_layers}).")
        if not (0 <= self.mid_layer < num_layers):
            raise ValueError(f"mid_layer={self.mid_layer} out of bounds [0, {num_layers}).")

        self.track_attention = bool(track_attention)
        self.active: bool = True
        self.captured_states: dict[str, torch.Tensor] = {}
        self.attn_attribution: dict[str, float] = {}

        self._context_span: tuple[int, int] | None = None
        self._query_span: tuple[int, int] | None = None
        self._handles: list[Any] = []
        self.prefill_calls: int = 0
        self.decode_skipped_calls: int = 0

        self._register_hooks()

    def set_token_spans(
        self,
        context_span: tuple[int, int] | None,
        query_span: tuple[int, int] | None,
    ) -> None:
        if context_span is not None:
            if len(context_span) != 2 or context_span[0] < 0 or context_span[1] < context_span[0]:
                raise ValueError(f"Invalid context_span: {context_span}")
        if query_span is not None:
            if len(query_span) != 2 or query_span[0] < 0 or query_span[1] < query_span[0]:
                raise ValueError(f"Invalid query_span: {query_span}")
        self._context_span = context_span
        self._query_span = query_span

    def reset(self) -> None:
        self.captured_states.clear()
        self.attn_attribution.clear()
        self.prefill_calls = 0
        self.decode_skipped_calls = 0

    def _register_hooks(self) -> None:
        self._handles.append(
            self.layers[self.early_layer].register_forward_hook(
                self._make_layer_hook("early_hidden", count_calls=True)
            )
        )
        self._handles.append(
            self.layers[self.mid_layer].register_forward_hook(
                self._make_layer_hook("mid_hidden", count_calls=False)
            )
        )
        if self.track_attention and hasattr(self.layers[self.mid_layer], "self_attn"):
            self._handles.append(
                self.layers[self.mid_layer].self_attn.register_forward_hook(
                    self._attn_hook,
                    with_kwargs=True,
                )
            )

    def _make_layer_hook(self, key: str, *, count_calls: bool):
        def hook(_module: nn.Module, _inputs: tuple[Any, ...], output: Any) -> None:
            if not self.active:
                return
            hidden = _extract_hidden_tensor(output)
            if hidden.ndim != 3:
                raise ValueError(f"Expected 3D hidden state [B, S, D], got {tuple(hidden.shape)}.")
            seq_len = int(hidden.shape[1])
            if seq_len <= 1:
                if count_calls:
                    self.decode_skipped_calls += 1
                return
            if count_calls:
                self.prefill_calls += 1
            self.captured_states[key] = hidden.detach().clone()

        return hook

    def _attn_hook(
        self,
        module: nn.Module,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
        output: Any,
    ) -> None:
        if not self.active or not self.track_attention:
            return
        if self._context_span is None or self._query_span is None:
            return

        hidden_states = kwargs.get("hidden_states")
        if hidden_states is None and len(args) > 0:
            hidden_states = args[0]
        if not isinstance(hidden_states, torch.Tensor) or hidden_states.ndim != 3:
            return
        seq_len = int(hidden_states.shape[1])
        if seq_len <= 1:
            return

        ctx_s, ctx_e = self._context_span
        q_s, q_e = self._query_span
        if ctx_e > seq_len or q_e > seq_len or q_e <= q_s:
            return

        if isinstance(output, (tuple, list)) and len(output) > 1 and isinstance(output[1], torch.Tensor):
            self._store_attn_stats(output[1].detach()[:, :, q_s:q_e, :], ctx_s, ctx_e, q_s, q_e)
            return

        if not (hasattr(module, "q_proj") and hasattr(module, "k_proj")):
            return
        head_dim = getattr(module, "head_dim", None)
        if head_dim is None:
            return
        scaling = float(getattr(module, "scaling", head_dim ** -0.5))

        with torch.no_grad():
            bsz = int(hidden_states.shape[0])
            q_slice = hidden_states[:, q_s:q_e, :]
            q_len = int(q_slice.shape[1])

            q_proj = module.q_proj(q_slice).view(bsz, q_len, -1, head_dim).transpose(1, 2)
            k_proj = module.k_proj(hidden_states).view(bsz, seq_len, -1, head_dim).transpose(1, 2)

            pos_emb = kwargs.get("position_embeddings")
            if pos_emb is None and len(args) > 1:
                pos_emb = args[1]
            if isinstance(pos_emb, tuple) and len(pos_emb) == 2:
                cos, sin = pos_emb
                q_cos = cos[:, q_s:q_e, :].unsqueeze(1)
                q_sin = sin[:, q_s:q_e, :].unsqueeze(1)
                k_cos = cos[:, :seq_len, :].unsqueeze(1)
                k_sin = sin[:, :seq_len, :].unsqueeze(1)
                q_proj = (q_proj * q_cos) + (self._rotate_half(q_proj) * q_sin)
                k_proj = (k_proj * k_cos) + (self._rotate_half(k_proj) * k_sin)

            n_q_heads = int(q_proj.shape[1])
            n_kv_heads = int(k_proj.shape[1])
            if n_kv_heads > 0 and n_q_heads % n_kv_heads == 0:
                k_proj = _repeat_kv(k_proj, n_q_heads // n_kv_heads)

            scores = torch.matmul(q_proj.float(), k_proj.float().transpose(-2, -1)) * scaling
            q_positions = torch.arange(q_s, q_e, device=scores.device).unsqueeze(1)
            k_positions = torch.arange(seq_len, device=scores.device).unsqueeze(0)
            causal = k_positions <= q_positions
            scores = scores.masked_fill(~causal.unsqueeze(0).unsqueeze(0), float("-inf"))
            weights = torch.softmax(scores, dim=-1)
            self._store_attn_stats(weights, ctx_s, ctx_e, q_s, q_e)

    @staticmethod
    def _rotate_half(x: torch.Tensor) -> torch.Tensor:
        x1 = x[..., : x.shape[-1] // 2]
        x2 = x[..., x.shape[-1] // 2 :]
        return torch.cat((-x2, x1), dim=-1)

    def _store_attn_stats(
        self,
        q_weights: torch.Tensor,
        ctx_s: int,
        ctx_e: int,
        q_s: int,
        q_e: int,
    ) -> None:
        mass_ctx = float(q_weights[:, :, :, ctx_s:ctx_e].sum(dim=-1).mean().item()) if ctx_e > ctx_s else 0.0
        mass_q = float(q_weights[:, :, :, q_s:q_e].sum(dim=-1).mean().item())
        self.attn_attribution = {
            "ctx_mass": mass_ctx,
            "query_mass": mass_q,
            "alpha": mass_ctx / (mass_q + 1e-8),
        }

    def get_states(self, query_pos: int = -1, context_pos: int = -1) -> tuple[torch.Tensor, torch.Tensor]:
        if "early_hidden" not in self.captured_states or "mid_hidden" not in self.captured_states:
            raise RuntimeError("Prefill hidden states have not been captured yet.")
        h_q = self.captured_states["early_hidden"][:, query_pos, :].squeeze(0).float()
        h_ctx = self.captured_states["mid_hidden"][:, context_pos, :].squeeze(0).float()
        return h_q, h_ctx

    def remove(self) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles.clear()
        self.active = False

    def __enter__(self) -> "LatentHookManager":
        return self

    def __exit__(self, _exc_type: Any, _exc_val: Any, _exc_tb: Any) -> None:
        self.remove()
