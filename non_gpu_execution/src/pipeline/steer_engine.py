"""CPU STEER-RAG (SurgiKV) Single-Pass Prefill, Gate & Generation Engine."""

from __future__ import annotations

import time
from typing import Any

import torch
from transformers import DynamicCache

from src.engine.conflict_detector import LatentConflictDetector, TriStateAction
from src.engine.kv_patcher import SurgicalKVPatcher
from src.models.hooks import LatentHookManager, resolve_decoder_layers


def _extract_eos_ids(model: Any, tokenizer: Any) -> set[int]:
    eos_ids: set[int] = set()
    tok_eos = getattr(tokenizer, "eos_token_id", None)
    if isinstance(tok_eos, int):
        eos_ids.add(tok_eos)
    cfg_eos = getattr(getattr(model, "config", None), "eos_token_id", None)
    if isinstance(cfg_eos, int):
        eos_ids.add(cfg_eos)
    elif isinstance(cfg_eos, (list, tuple)):
        eos_ids.update(int(x) for x in cfg_eos)
    return eos_ids


class SteerRAGEngine:
    """CPU-optimized STEER-RAG engine reusing prefill DynamicCache across decoding."""

    def __init__(
        self,
        model: torch.nn.Module,
        tokenizer: Any,
        detector: LatentConflictDetector,
        patcher: SurgicalKVPatcher,
        v_steer: torch.Tensor,
        *,
        early_layer: int | None = None,
        mid_layer: int | None = None,
        max_input_tokens: int = 1024,
        max_context_tokens: int = 512,
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.detector = detector
        self.patcher = patcher

        if not isinstance(v_steer, torch.Tensor) or v_steer.numel() == 0:
            raise ValueError("v_steer must be a non-empty torch.Tensor.")
        self.v_steer = v_steer.detach().float().cpu()

        layers = resolve_decoder_layers(model)
        num_layers = len(layers)
        self.early_layer = (num_layers // 3) if early_layer is None else int(early_layer)
        self.mid_layer = (num_layers // 2) if mid_layer is None else int(mid_layer)
        self.max_input_tokens = int(max_input_tokens)
        self.max_context_tokens = int(max_context_tokens)
        self.eos_ids = _extract_eos_ids(model, tokenizer)

    def _build_prompt_and_spans(
        self,
        query: str,
        context: str,
    ) -> tuple[str, tuple[int, int] | None, tuple[int, int]]:
        clean_q = query.strip()
        clean_ctx = context.strip()

        if clean_ctx:
            q_overhead = len(self.tokenizer(clean_q, add_special_tokens=True).input_ids) + 96
            safe_ctx_budget = min(self.max_context_tokens, max(32, self.max_input_tokens - q_overhead))
            ctx_ids = self.tokenizer(clean_ctx, add_special_tokens=False).input_ids
            if len(ctx_ids) > safe_ctx_budget:
                clean_ctx = self.tokenizer.decode(
                    ctx_ids[:safe_ctx_budget],
                    skip_special_tokens=True,
                ).strip()

        sys_msg = (
            "You are a factual question-answering assistant. "
            "Provide a concise direct answer phrase."
        )
        user_msg = (
            f"Context:\n{clean_ctx}\n\nQuestion: {clean_q}\nAnswer:"
            if clean_ctx
            else f"Question: {clean_q}\nAnswer:"
        )

        if hasattr(self.tokenizer, "apply_chat_template") and getattr(self.tokenizer, "chat_template", None):
            prompt = self.tokenizer.apply_chat_template(
                [{"role": "system", "content": sys_msg}, {"role": "user", "content": user_msg}],
                tokenize=False,
                add_generation_prompt=True,
            )
        else:
            prompt = f"{sys_msg}\n\n{user_msg}"

        ctx_span: tuple[int, int] | None = None
        if clean_ctx:
            c_start = prompt.find(clean_ctx)
            if c_start == -1:
                raise RuntimeError("Failed to locate context substring inside prompt.")
            ctx_span = (c_start, c_start + len(clean_ctx))
            q_search_from = ctx_span[1]
        else:
            q_search_from = 0

        q_start = prompt.find(clean_q, q_search_from)
        if q_start == -1:
            raise RuntimeError("Failed to locate query substring inside prompt.")
        return prompt, ctx_span, (q_start, q_start + len(clean_q))

    @staticmethod
    def _char_span_to_token_span(offsets: list[tuple[int, int]], char_span: tuple[int, int]) -> tuple[int, int]:
        c_start, c_end = char_span
        matching = [
            idx for idx, (tok_s, tok_e) in enumerate(offsets) if tok_e > tok_s and tok_e > c_start and tok_s < c_end
        ]
        if not matching:
            raise RuntimeError(f"Character span {char_span} mapped to zero tokens.")
        return matching[0], matching[-1] + 1

    def _tokenize_with_spans(
        self,
        prompt: str,
        ctx_char_span: tuple[int, int] | None,
        q_char_span: tuple[int, int],
    ) -> tuple[dict[str, torch.Tensor], tuple[int, int] | None, tuple[int, int]]:
        enc = self.tokenizer(
            prompt,
            return_tensors="pt",
            return_offsets_mapping=True,
            truncation=True,
            max_length=self.max_input_tokens,
        )
        offsets = [(int(s), int(e)) for s, e in enc.pop("offset_mapping")[0].tolist()]
        ctx_tok = self._char_span_to_token_span(offsets, ctx_char_span) if ctx_char_span is not None else None
        q_tok = self._char_span_to_token_span(offsets, q_char_span)
        return enc, ctx_tok, q_tok

    @torch.no_grad()
    def generate(
        self,
        query: str,
        context: str = "",
        *,
        max_new_tokens: int = 24,
        track_attention: bool = True,
    ) -> dict[str, Any]:
        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must be a non-empty string.")
        if max_new_tokens <= 0:
            raise ValueError("max_new_tokens must be positive.")

        t0 = time.perf_counter()
        prompt, ctx_char_span, q_char_span = self._build_prompt_and_spans(query, context)
        enc, ctx_tok_span, q_tok_span = self._tokenize_with_spans(prompt, ctx_char_span, q_char_span)

        input_ids = enc["input_ids"]
        attention_mask = enc["attention_mask"]
        seq_len = int(input_ids.shape[1])

        cache = DynamicCache()
        hook_mgr = LatentHookManager(
            self.model,
            early_layer=self.early_layer,
            mid_layer=self.mid_layer,
            track_attention=track_attention,
        )
        hook_mgr.set_token_spans(context_span=ctx_tok_span, query_span=q_tok_span)

        try:
            prefill_out = self.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                cache=cache,
                use_cache=True,
            )
            h_q, h_ctx = hook_mgr.get_states(query_pos=q_tok_span[1] - 1, context_pos=seq_len - 1)
            alpha = hook_mgr.attn_attribution.get("alpha")
        finally:
            hook_mgr.remove()

        has_context = ctx_tok_span is not None and ctx_tok_span[1] > ctx_tok_span[0]
        decision = self.detector.route(h_q, h_ctx, has_context=has_context, alpha=alpha)

        if decision.action == TriStateAction.EARLY_EXIT:
            del prefill_out
            del cache
            return {
                "action": decision.action.value,
                "answer": "",
                "abstained": True,
                "prompt_tokens": seq_len,
                "decode_tokens": 0,
                "flops_saved": "100%",
                "latency_ms": (time.perf_counter() - t0) * 1000.0,
                "decision": decision.to_dict(),
                "context_span": ctx_tok_span,
                "query_span": q_tok_span,
            }

        next_logits = prefill_out.logits[:, -1, :]
        if decision.action == TriStateAction.STEER and has_context:
            assert ctx_tok_span is not None
            self.patcher.patch_kv_cache(
                cache,
                context_start=ctx_tok_span[0],
                context_end=ctx_tok_span[1],
                v_steer=self.v_steer,
                steering_scale=decision.steering_scale,
            )
            if ctx_tok_span[1] < seq_len:
                cache.crop(-1)
                step_out = self.model(
                    input_ids=input_ids[:, -1:],
                    attention_mask=attention_mask,
                    cache=cache,
                    use_cache=True,
                )
                next_logits = step_out.logits[:, -1, :]

        generated_ids: list[int] = []
        cur_mask = attention_mask
        for _ in range(max_new_tokens):
            next_tok = torch.argmax(next_logits, dim=-1, keepdim=True)
            tok_id = int(next_tok.item())
            if tok_id in self.eos_ids:
                break
            generated_ids.append(tok_id)
            cur_mask = torch.cat(
                [cur_mask, torch.ones((cur_mask.shape[0], 1), dtype=cur_mask.dtype)],
                dim=1,
            )
            decode_out = self.model(
                input_ids=next_tok,
                attention_mask=cur_mask,
                cache=cache,
                use_cache=True,
            )
            next_logits = decode_out.logits[:, -1, :]

        answer_text = self.tokenizer.decode(generated_ids, skip_special_tokens=True).strip()
        decode_count = len(generated_ids)
        return {
            "action": decision.action.value,
            "answer": answer_text,
            "abstained": False,
            "prompt_tokens": seq_len,
            "decode_tokens": decode_count,
            "flops_saved": "0%" if decode_count > 0 else "100%",
            "latency_ms": (time.perf_counter() - t0) * 1000.0,
            "decision": decision.to_dict(),
            "context_span": ctx_tok_span,
            "query_span": q_tok_span,
        }
