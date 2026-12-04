"""Prefill-only latent forward hook engine for STEER-RAG (SurgiKV).

Captures early query states (``h_q`` at layer ``L/3``), mid context states
(``h_ctx`` at layer ``L/2``), and optional lightweight query-to-context
attention attribution (``attn_attr``) during prefill (``seq_len > 1``) while
guaranteeing zero memory overhead or leaks into autoregressive decoding
(``seq_len == 1``).
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn


def resolve_decoder_layers(model: nn.Module) -> nn.ModuleList:
    """Locate the transformer decoder layer stack across HF architectures."""
    candidates = (
        ("model", "layers"),       # Qwen2, Llama, Mistral, Phi3/4
        ("transformer", "h"),      # GPT-2 / Qwen1
        ("gpt_neox", "layers"),    # Pythia / NeoX
        ("layers",),
    )
    for chain in candidates:
        obj: Any = model
        found = True
        for attr in chain:
            if not hasattr(obj, attr):
                found = False
                break
            obj = getattr(obj, attr)
        if found and isinstance(obj, (nn.ModuleList, list, tuple)) and len(obj) > 0:
            return obj  # type: ignore[return-value]
    raise ValueError(
        f"Could not locate decoder layers on model of type {type(model).__name__}."
    )


def _extract_hidden_tensor(output: Any) -> torch.Tensor:
    """Normalize decoder layer output across transformers 4.x (tuple) and 5.x (Tensor)."""
    if isinstance(output, torch.Tensor):
        return output
    if isinstance(output, (tuple, list)) and len(output) > 0 and isinstance(output[0], torch.Tensor):
        return output[0]
    raise TypeError(f"Unexpected decoder layer output type: {type(output).__name__}")


def _repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    """Expand GQA key states from [B, n_kv, S, D] to [B, n_heads, S, D]."""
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
        capture_on_cpu: bool = True,
        track_attention: bool = True,
    ) -> None:
        """Attach prefill hooks to ``model``.

        Args:
            model: Loaded causal language model.
            early_layer: Layer index for ``h_q`` (defaults to ``num_layers // 3``).
            mid_layer: Layer index for ``h_ctx`` (defaults to ``num_layers // 2``).
            capture_on_cpu: If True, immediately detaches and moves captured
                states to CPU to prevent VRAM accumulation.
            track_attention: If True and token spans are configured via
                ``set_token_spans()``, computes O(seq_len) query-to-context
                attention attribution at ``mid_layer`` without allocating an
                ``S x S`` attention matrix.
        """
        self.layers = resolve_decoder_layers(model)
        num_layers = len(self.layers)

        self.early_layer = (num_layers // 3) if early_layer is None else int(early_layer)
        self.mid_layer = (num_layers // 2) if mid_layer is None else int(mid_layer)
        if not (0 <= self.early_layer < num_layers):
            raise ValueError(f"early_layer={self.early_layer} out of bounds [0, {num_layers}).")
        if not (0 <= self.mid_layer < num_layers):
            raise ValueError(f"mid_layer={self.mid_layer} out of bounds [0, {num_layers}).")

        self.capture_on_cpu = bool(capture_on_cpu)
        self.track_attention = bool(track_attention)
        self.active: bool = True
        self.captured_states: dict[str, torch.Tensor] = {}
        self.attn_attribution: dict[str, float] = {}
        self.ctx_token_weights: torch.Tensor | None = None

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
        """Set ``(start, end)`` token spans for optional attention attribution."""
        if context_span is not None:
            if len(context_span) != 2 or context_span[0] < 0 or context_span[1] < context_span[0]:
                raise ValueError(f"Invalid context_span: {context_span}")
        if query_span is not None:
            if len(query_span) != 2 or query_span[0] < 0 or query_span[1] < query_span[0]:
                raise ValueError(f"Invalid query_span: {query_span}")
        self._context_span = context_span
        self._query_span = query_span

    def reset(self) -> None:
        """Clear captured tensors and counters between queries without detaching hooks."""
        self.captured_states.clear()
        self.attn_attribution.clear()
        self.ctx_token_weights = None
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
            detached = hidden.detach()
            if self.capture_on_cpu:
                detached = detached.to(device="cpu")
            self.captured_states[key] = detached

        return hook

    def _attn_hook(
        self,
        module: nn.Module,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
        output: Any,
    ) -> None:
        """Compute lightweight O(seq_len) attention attribution during prefill only."""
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

        # Fast path when eager attention already computed weights.
        if isinstance(output, (tuple, list)) and len(output) > 1 and isinstance(output[1], torch.Tensor):
            attn_weights = output[1].detach()
            q_rows = attn_weights[:, :, q_s:q_e, :]
            self._store_attn_stats(q_rows, ctx_s, ctx_e, q_s, q_e)
            return

        # O(S) fallback for SDPA: compute query-boundary attention weights only.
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

            q_view = module.q_proj(q_slice).view(bsz, q_len, -1, head_dim)
            k_view = module.k_proj(hidden_states).view(bsz, seq_len, -1, head_dim)
            # Qwen3 applies per-head RMSNorm (q_norm / k_norm) prior to rotary embeddings.
            if hasattr(module, "q_norm") and module.q_norm is not None:
                q_view = module.q_norm(q_view)
            if hasattr(module, "k_norm") and module.k_norm is not None:
                k_view = module.k_norm(k_view)
            q_proj = q_view.transpose(1, 2)
            k_proj = k_view.transpose(1, 2)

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
            # Causal mask for query positions [q_s:q_e] attending to keys [0:seq_len].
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
        if ctx_e > ctx_s:
            ctx_slice = q_weights[:, :, :, ctx_s:ctx_e]
            mass_ctx = float(ctx_slice.sum(dim=-1).mean().item())
            token_scores = ctx_slice.mean(dim=(0, 1, 2)).detach().float().cpu()
            total_score = float(token_scores.sum().item())
            self.ctx_token_weights = (token_scores / total_score) if total_score > 1e-12 else None
        else:
            mass_ctx = 0.0
            self.ctx_token_weights = None
        mass_q = float(q_weights[:, :, :, q_s:q_e].sum(dim=-1).mean().item())
        self.attn_attribution = {
            "ctx_mass": mass_ctx,
            "query_mass": mass_q,
            "alpha": mass_ctx / (mass_q + 1e-8),
        }

    def get_states(
        self,
        query_pos: int = -1,
        context_pos: int = -1,
        *,
        query_span: tuple[int, int] | None = None,
        context_span: tuple[int, int] | None = None,
        pool_context_with_attention: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Extract ``(h_q, h_ctx)`` vectors from captured prefill states.

        When ``query_span=(q_start, q_end)`` is provided, ``h_q`` is mean-pooled
        across query tokens to eliminate single-token punctuation variance.
        When ``context_span=(c_start, c_end)`` is provided and attention weights
        over context tokens are available, ``h_ctx`` uses attention-weighted
        pooling over attended context tokens so filler noise does not inflate ``D_E``.
        """
        if "early_hidden" not in self.captured_states or "mid_hidden" not in self.captured_states:
            raise RuntimeError("Prefill hidden states have not been captured yet.")
        early = self.captured_states["early_hidden"]
        mid = self.captured_states["mid_hidden"]
        if query_span is not None:
            q_s, q_e = query_span
            if not (0 <= q_s < q_e <= int(early.shape[1])):
                raise ValueError(
                    f"Invalid query_span={query_span} for seq_len={int(early.shape[1])}."
                )
            h_q = early[:, q_s:q_e, :].mean(dim=1).squeeze(0).float()
        else:
            h_q = early[:, query_pos, :].squeeze(0).float()

        effective_ctx_span = context_span if context_span is not None else self._context_span
        h_ctx: torch.Tensor | None = None
        if (
            pool_context_with_attention
            and effective_ctx_span is not None
            and self.ctx_token_weights is not None
        ):
            c_s, c_e = effective_ctx_span
            if 0 <= c_s < c_e <= int(mid.shape[1]) and int(self.ctx_token_weights.numel()) == (c_e - c_s):
                ctx_states = mid[0, c_s:c_e, :].float()
                weights = self.ctx_token_weights.to(device=ctx_states.device, dtype=torch.float32)
                h_ctx = torch.matmul(weights, ctx_states)

        if h_ctx is None:
            h_ctx = mid[:, context_pos, :].squeeze(0).float()
        return h_q, h_ctx

    def remove(self) -> None:
        """Detach all registered PyTorch forward hooks."""
        for handle in self._handles:
            handle.remove()
        self._handles.clear()
        self.active = False

    def __enter__(self) -> "LatentHookManager":
        return self

    def __exit__(self, _exc_type: Any, _exc_val: Any, _exc_tb: Any) -> None:
        self.remove()
