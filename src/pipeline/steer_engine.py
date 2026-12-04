"""Master STEER-RAG (SurgiKV) Dual-Path Prefill, Verification & Steering Engine."""

from __future__ import annotations

import copy
import math
import re
import time
from typing import Any, Sequence

import torch
import torch.nn.functional as F
from transformers import DynamicCache

from src.engine.conflict_detector import LatentConflictDetector, TriStateAction
from src.engine.kv_patcher import SurgicalKVPatcher
from src.engine.verifier import (
    MultiSourceCorroborator,
    NLIVerifier,
    SemanticClusterer,
    is_explicit_abstention,
)
from src.models.hooks import LatentHookManager, resolve_decoder_layers

_PASSAGE_SPLIT_RE = re.compile(r"(?:^|\n\n)\[\d+\]\s*")


def compute_dual_view_logit_metrics(
    logits_cb: torch.Tensor,
    logits_rag: torch.Tensor,
) -> dict[str, float]:
    """Compare closed-book vs. context-conditioned first-token distributions."""
    lp_cb = F.log_softmax(logits_cb.squeeze(0).detach().float(), dim=-1)
    lp_rag = F.log_softmax(logits_rag.squeeze(0).detach().float(), dim=-1)
    p_cb = lp_cb.exp()
    p_rag = lp_rag.exp()

    vocab_size = max(2, int(lp_cb.shape[-1]))
    inv_log_v = 1.0 / math.log(vocab_size)
    inv_log_2 = 1.0 / math.log(2.0)

    cb_ent = float((-torch.sum(p_cb * lp_cb)).item()) * inv_log_v
    rag_ent = float((-torch.sum(p_rag * lp_rag)).item()) * inv_log_v

    m = torch.clamp(0.5 * (p_cb + p_rag), min=1e-12)
    log_m = m.log()
    kl_cb = torch.sum(p_cb * (lp_cb - log_m))
    kl_rag = torch.sum(p_rag * (lp_rag - log_m))
    jsd = float((0.5 * (kl_cb + kl_rag)).item()) * inv_log_2

    top1_agree = 1.0 if int(torch.argmax(p_cb).item()) == int(torch.argmax(p_rag).item()) else 0.0
    return {
        "cb_entropy": float(max(0.0, min(1.0, cb_ent))),
        "rag_entropy": float(max(0.0, min(1.0, rag_ent))),
        "logit_js": float(max(0.0, min(1.0, jsd))),
        "top1_agree": top1_agree,
    }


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


def split_numbered_passages(context: str) -> list[str]:
    """Split numbered ``[1] ... [2] ...`` RAG contexts into clean passage strings."""
    cleaned = context.strip()
    if not cleaned:
        return []
    parts = [p.strip() for p in _PASSAGE_SPLIT_RE.split(cleaned) if p.strip()]
    return parts if parts else [cleaned]


class SteerRAGEngine:
    """Dual-path RAG controller with NLI verification, decoupled PK override, & early exit."""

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
        max_input_tokens: int = 2048,
        max_context_tokens: int = 1500,
        enable_dual_view: bool = True,
        contrastive_decode_weight: float = 0.45,
        verifier: NLIVerifier | None = None,
        corroborator: MultiSourceCorroborator | None = None,
        decouple_pk_steer: bool = True,
        enable_dual_path: bool = False,
        k_traces: int = 3,
        concise_prompt: bool = True,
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
        self.enable_dual_view = bool(enable_dual_view)
        self.contrastive_decode_weight = float(contrastive_decode_weight)
        self.verifier = verifier
        self.corroborator = corroborator
        self.clusterer = SemanticClusterer(verifier=verifier)
        self.decouple_pk_steer = bool(decouple_pk_steer)
        self.enable_dual_path = bool(enable_dual_path)
        self.k_traces = max(1, int(k_traces))
        self.concise_prompt = bool(concise_prompt)
        self.eos_ids = _extract_eos_ids(model, tokenizer)

    def _build_prompt_and_spans(
        self,
        query: str,
        context: str,
        *,
        concise_override: bool | None = None,
    ) -> tuple[str, tuple[int, int] | None, tuple[int, int]]:
        """Render prompt with exact character-to-token span boundaries."""
        clean_q = query.strip()
        clean_ctx = context.strip()

        if clean_ctx:
            q_overhead = len(self.tokenizer(clean_q, add_special_tokens=True).input_ids) + 128
            safe_ctx_budget = min(self.max_context_tokens, max(32, self.max_input_tokens - q_overhead))
            ctx_ids = self.tokenizer(clean_ctx, add_special_tokens=False).input_ids
            if len(ctx_ids) > safe_ctx_budget:
                clean_ctx = self.tokenizer.decode(
                    ctx_ids[:safe_ctx_budget],
                    skip_special_tokens=True,
                ).strip()

        use_concise = self.concise_prompt if concise_override is None else bool(concise_override)
        if use_concise:
            if clean_ctx:
                sys_msg = (
                    "You are a factual question-answering assistant. "
                    "Provide a single concise direct answer phrase (at most 8 words). "
                    "If the context does not contain enough information, reply strictly with [ABSTAIN]."
                )
            else:
                sys_msg = (
                    "You are a factual question-answering assistant. "
                    "Answer from your own knowledge in one concise phrase (at most 8 words). "
                    "If you do not know, reply strictly with [ABSTAIN]."
                )
        else:
            sys_msg = (
                "You are a factual question-answering assistant. "
                "Provide a concise direct answer phrase."
            )

        if clean_ctx:
            user_msg = f"Context:\n{clean_ctx}\n\nQuestion: {clean_q}\nAnswer:"
        else:
            user_msg = f"Question: {clean_q}\nAnswer:"

        if hasattr(self.tokenizer, "apply_chat_template") and getattr(self.tokenizer, "chat_template", None):
            prompt = self.tokenizer.apply_chat_template(
                [
                    {"role": "system", "content": sys_msg},
                    {"role": "user", "content": user_msg},
                ],
                tokenize=False,
                add_generation_prompt=True,
            )
        else:
            prompt = f"{sys_msg}\n\n{user_msg}"

        ctx_span: tuple[int, int] | None = None
        if clean_ctx:
            c_start = prompt.find(clean_ctx)
            if c_start == -1:
                raise RuntimeError("Failed to locate context substring inside rendered prompt.")
            ctx_span = (c_start, c_start + len(clean_ctx))
            q_search_from = ctx_span[1]
        else:
            q_search_from = 0

        q_start = prompt.find(clean_q, q_search_from)
        if q_start == -1:
            raise RuntimeError("Failed to locate query substring inside rendered prompt.")
        q_span = (q_start, q_start + len(clean_q))
        return prompt, ctx_span, q_span

    @staticmethod
    def _char_span_to_token_span(
        offsets: list[tuple[int, int]],
        char_span: tuple[int, int],
    ) -> tuple[int, int]:
        c_start, c_end = char_span
        matching = [
            idx
            for idx, (tok_s, tok_e) in enumerate(offsets)
            if tok_e > tok_s and tok_e > c_start and tok_s < c_end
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
        """Tokenize prompt and map character spans to exact token index intervals."""
        is_fast = getattr(self.tokenizer, "is_fast", False)
        if is_fast:
            enc = self.tokenizer(
                prompt,
                return_tensors="pt",
                return_offsets_mapping=True,
                truncation=True,
                max_length=self.max_input_tokens,
            )
            offsets = [(int(s), int(e)) for s, e in enc.pop("offset_mapping")[0].tolist()]
            ctx_tok = (
                self._char_span_to_token_span(offsets, ctx_char_span)
                if ctx_char_span is not None
                else None
            )
            q_tok = self._char_span_to_token_span(offsets, q_char_span)
            return enc, ctx_tok, q_tok

        enc = self.tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=self.max_input_tokens,
        )
        seq_len = int(enc["input_ids"].shape[1])
        q_tok = (max(0, seq_len - 8), seq_len)
        ctx_tok = None
        if ctx_char_span is not None:
            prefix_len = len(
                self.tokenizer(prompt[: ctx_char_span[0]], add_special_tokens=True).input_ids
            )
            ctx_end_len = len(
                self.tokenizer(prompt[: ctx_char_span[1]], add_special_tokens=True).input_ids
            )
            ctx_tok = (min(prefix_len, seq_len - 1), min(max(ctx_end_len, prefix_len + 1), seq_len))
        return enc, ctx_tok, q_tok

    def _find_passage_token_spans(
        self,
        prompt: str,
        passages: Sequence[str],
    ) -> list[tuple[int, int] | None]:
        """Locate token ranges for individual sub-passages for targeted KV masking."""
        if not passages or not getattr(self.tokenizer, "is_fast", False):
            return [None] * len(passages)
        enc = self.tokenizer(
            prompt,
            return_tensors="pt",
            return_offsets_mapping=True,
            truncation=True,
            max_length=self.max_input_tokens,
        )
        offsets = [(int(s), int(e)) for s, e in enc["offset_mapping"][0].tolist()]
        spans: list[tuple[int, int] | None] = []
        search_from = 0
        for p in passages:
            idx = prompt.find(p, search_from)
            if idx == -1:
                idx = prompt.find(p)
            if idx == -1:
                spans.append(None)
                continue
            try:
                tok_span = self._char_span_to_token_span(offsets, (idx, idx + len(p)))
                spans.append(tok_span)
                search_from = idx + len(p)
            except RuntimeError:
                spans.append(None)
        return spans

    @torch.no_grad()
    def extract_closed_book_state(
        self,
        query: str,
        hook_mgr: LatentHookManager | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        """Run a lightweight query-only prefill pass returning ``(h_q_cb, logits_cb, enc)``."""
        cb_prompt, _, cb_q_char = self._build_prompt_and_spans(query, "")
        cb_enc, _, cb_q_tok = self._tokenize_with_spans(cb_prompt, None, cb_q_char)
        device = next(self.model.parameters()).device
        cb_ids = cb_enc["input_ids"].to(device)
        cb_mask = cb_enc["attention_mask"].to(device)
        cb_len = int(cb_ids.shape[1])

        own_mgr = hook_mgr is None
        mgr = (
            LatentHookManager(
                self.model,
                early_layer=self.early_layer,
                mid_layer=self.mid_layer,
                capture_on_cpu=True,
                track_attention=False,
            )
            if own_mgr
            else hook_mgr
        )
        assert mgr is not None
        prev_track = mgr.track_attention
        mgr.track_attention = False
        mgr.reset()
        try:
            cb_out = self.model(input_ids=cb_ids, attention_mask=cb_mask, use_cache=False)
            h_q_cb, _ = mgr.get_states(
                query_pos=max(0, cb_q_tok[1] - 1),
                context_pos=max(0, cb_len - 1),
                query_span=cb_q_tok,
                pool_context_with_attention=False,
            )
        finally:
            mgr.track_attention = prev_track
            if own_mgr:
                mgr.remove()
        return h_q_cb, cb_out.logits[:, -1, :].detach(), cb_enc

    @torch.no_grad()
    def _decode_sequence(
        self,
        next_logits: torch.Tensor,
        attention_mask: torch.Tensor,
        cache: DynamicCache,
        *,
        max_new_tokens: int,
        cb_next_logits: torch.Tensor | None = None,
        cb_mask: torch.Tensor | None = None,
        cb_cache: DynamicCache | None = None,
        raw_next_logits: torch.Tensor | None = None,
        raw_mask: torch.Tensor | None = None,
        raw_cache: DynamicCache | None = None,
        cad_weight: float = 0.0,
    ) -> tuple[str, int]:
        """Autoregressively decode tokens with optional full-sequence Inverse-CAD."""
        device = attention_mask.device
        cur_mask = attention_mask
        cur_cb_mask = cb_mask
        cur_raw_mask = raw_mask
        generated_ids: list[int] = []

        for _step_idx in range(max_new_tokens):
            if cad_weight > 0.0 and cb_next_logits is not None:
                lp_steer = F.log_softmax(next_logits.float(), dim=-1)
                lp_cb = F.log_softmax(cb_next_logits.float(), dim=-1)
                score = lp_steer + (cad_weight * lp_cb)
                if raw_next_logits is not None:
                    lp_raw = F.log_softmax(raw_next_logits.float(), dim=-1)
                    excess = torch.clamp(lp_raw - lp_cb, min=0.0)
                    score = score - (0.5 * cad_weight * excess)
                next_tok = torch.argmax(score, dim=-1, keepdim=True)
            else:
                next_tok = torch.argmax(next_logits, dim=-1, keepdim=True)

            tok_id = int(next_tok.item())
            if tok_id in self.eos_ids:
                break
            generated_ids.append(tok_id)

            one_col = torch.ones((cur_mask.shape[0], 1), dtype=cur_mask.dtype, device=device)
            cur_mask = torch.cat([cur_mask, one_col], dim=1)
            decode_out = self.model(
                input_ids=next_tok,
                attention_mask=cur_mask,
                cache=cache,
                use_cache=True,
            )
            next_logits = decode_out.logits[:, -1, :]

            if cad_weight > 0.0 and cb_cache is not None and cur_cb_mask is not None:
                cur_cb_mask = torch.cat(
                    [cur_cb_mask, torch.ones((cur_cb_mask.shape[0], 1), dtype=cur_cb_mask.dtype, device=device)],
                    dim=1,
                )
                cb_step = self.model(
                    input_ids=next_tok,
                    attention_mask=cur_cb_mask,
                    cache=cb_cache,
                    use_cache=True,
                )
                cb_next_logits = cb_step.logits[:, -1, :]

            if cad_weight > 0.0 and raw_cache is not None and cur_raw_mask is not None:
                cur_raw_mask = torch.cat(
                    [cur_raw_mask, torch.ones((cur_raw_mask.shape[0], 1), dtype=cur_raw_mask.dtype, device=device)],
                    dim=1,
                )
                raw_step = self.model(
                    input_ids=next_tok,
                    attention_mask=cur_raw_mask,
                    cache=raw_cache,
                    use_cache=True,
                )
                raw_next_logits = raw_step.logits[:, -1, :]

        text = self.tokenizer.decode(generated_ids, skip_special_tokens=True).strip()
        return text, len(generated_ids)

    @torch.no_grad()
    def _run_greedy_short_answer(self, prompt: str, *, max_new_tokens: int = 16) -> str:
        device = next(self.model.parameters()).device
        enc = self.tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=self.max_input_tokens,
        )
        in_ids = enc["input_ids"].to(device)
        in_mask = enc["attention_mask"].to(device)
        out_ids = self.model.generate(
            input_ids=in_ids,
            attention_mask=in_mask,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=self.tokenizer.pad_token_id,
        )
        return self.tokenizer.decode(out_ids[0, int(in_ids.shape[1]) :], skip_special_tokens=True).strip()

    @torch.no_grad()
    def extract_trace_and_self_eval(
        self,
        query: str,
        context: str = "",
        *,
        k_traces: int | None = None,
        max_trace_tokens: int = 32,
    ) -> dict[str, Any]:
        """Sample ``K`` path-specific candidates and extract post-reasoning self-eval state."""
        k = self.k_traces if k_traces is None else max(1, int(k_traces))
        prompt, _, _ = self._build_prompt_and_spans(query, context)
        device = next(self.model.parameters()).device
        enc = self.tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=self.max_input_tokens,
        )
        in_ids = enc["input_ids"].to(device)
        in_mask = enc["attention_mask"].to(device)
        p_len = int(in_ids.shape[1])

        candidates: list[str] = []
        for idx in range(k):
            if k > 1 and idx > 0:
                out_ids = self.model.generate(
                    input_ids=in_ids,
                    attention_mask=in_mask,
                    max_new_tokens=max_trace_tokens,
                    do_sample=True,
                    temperature=0.7,
                    top_p=0.95,
                    pad_token_id=self.tokenizer.pad_token_id,
                )
            else:
                out_ids = self.model.generate(
                    input_ids=in_ids,
                    attention_mask=in_mask,
                    max_new_tokens=max_trace_tokens,
                    do_sample=False,
                    pad_token_id=self.tokenizer.pad_token_id,
                )
            cand = self.tokenizer.decode(out_ids[0, p_len:], skip_special_tokens=True).strip()
            candidates.append(cand)

        clustered = self.clusterer.cluster(query, candidates)
        maj_ans = clustered["majority_answer"] or (candidates[0] if candidates else "")

        # Post-reasoning self-evaluation forward pass reading mid-layer hidden state.
        eval_prompt = (
            f"Question: {query.strip()}\n"
            f"Proposed answer: {maj_ans}\n"
            "Is the proposed answer factually reliable? Answer Yes or No.\nAnswer:"
        )
        eval_enc = self.tokenizer(
            eval_prompt,
            return_tensors="pt",
            truncation=True,
            max_length=self.max_input_tokens,
        )
        eval_ids = eval_enc["input_ids"].to(device)
        eval_mask = eval_enc["attention_mask"].to(device)

        hook_mgr = LatentHookManager(
            self.model,
            early_layer=self.early_layer,
            mid_layer=self.mid_layer,
            capture_on_cpu=True,
            track_attention=False,
        )
        try:
            _ = self.model(input_ids=eval_ids, attention_mask=eval_mask, use_cache=False)
            mid_hidden = hook_mgr.captured_states["mid_hidden"].squeeze(0).float()
            h_cond = mid_hidden.mean(dim=0)
        finally:
            hook_mgr.remove()

        return {
            "candidates": candidates,
            "majority_answer": maj_ans,
            "majority_fraction": clustered["majority_fraction"],
            "abstain_fraction": clustered["abstain_fraction"],
            "semantic_entropy": clustered["semantic_entropy"],
            "h_cond": h_cond,
        }

    @torch.no_grad()
    def generate(
        self,
        query: str,
        context: str = "",
        *,
        max_new_tokens: int = 32,
        track_attention: bool = True,
        steering_scale_override: float | None = None,
        decouple_pk_steer_override: bool | None = None,
    ) -> dict[str, Any]:
        """Execute prefill, verification/dual-view gate, decoupled/KV steer, and decode."""
        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must be a non-empty string.")
        if max_new_tokens <= 0:
            raise ValueError(f"max_new_tokens must be positive, got {max_new_tokens}.")

        t0 = time.perf_counter()
        prompt, ctx_char_span, q_char_span = self._build_prompt_and_spans(query, context)
        enc, ctx_tok_span, q_tok_span = self._tokenize_with_spans(prompt, ctx_char_span, q_char_span)

        device = next(self.model.parameters()).device
        input_ids = enc["input_ids"].to(device)
        attention_mask = enc["attention_mask"].to(device)
        seq_len = int(input_ids.shape[1])
        if seq_len <= 1:
            raise ValueError("Prompt tokenized to <= 1 token; prefill hooks require seq_len > 1.")

        has_context = ctx_tok_span is not None and ctx_tok_span[1] > ctx_tok_span[0]
        cache = DynamicCache()
        hook_mgr = LatentHookManager(
            self.model,
            early_layer=self.early_layer,
            mid_layer=self.mid_layer,
            capture_on_cpu=True,
            track_attention=track_attention,
        )
        hook_mgr.set_token_spans(context_span=ctx_tok_span, query_span=q_tok_span)

        cb_h_q: torch.Tensor | None = None
        cb_enc: dict[str, torch.Tensor] | None = None
        dual_metrics: dict[str, float] = {}
        try:
            prefill_out = self.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                cache=cache,
                use_cache=True,
            )
            h_q, h_ctx = hook_mgr.get_states(
                query_pos=q_tok_span[1] - 1,
                context_pos=seq_len - 1,
                query_span=q_tok_span,
                context_span=ctx_tok_span,
                pool_context_with_attention=True,
            )
            alpha = hook_mgr.attn_attribution.get("alpha")
            raw_rag_logits_0 = prefill_out.logits[:, -1, :].detach()

            if has_context and (self.enable_dual_view or self.enable_dual_path or self.verifier is not None):
                cb_h_q, cb_logits_0, cb_enc = self.extract_closed_book_state(query, hook_mgr=hook_mgr)
                dual_metrics = compute_dual_view_logit_metrics(cb_logits_0, raw_rag_logits_0)
        finally:
            hook_mgr.remove()

        h_ctx_norm = h_ctx / (torch.linalg.norm(h_ctx) + 1e-12)
        v_unit = self.v_steer / (torch.linalg.norm(self.v_steer) + 1e-12)
        v_steer_align = float(torch.dot(h_ctx_norm, v_unit).item()) if h_ctx.numel() == v_unit.numel() else 0.0

        # Optional Stage 1-4: NLI Verification, Multi-Trace Semantic Entropy & Dual-Belief Features.
        nli_suff_entail: float | None = None
        nli_pk_contradict: float | None = None
        sem_entropy_pk: float | None = None
        sem_entropy_ck: float | None = None
        answers_equivalent: bool | None = None
        contradicted_indices: list[int] = []
        pk_cand_answer: str | None = None
        ck_cand_answer: str | None = None
        dual_feature_vec: torch.Tensor | None = None
        passages = split_numbered_passages(context) if has_context else []

        if has_context and (self.verifier is not None or self.enable_dual_path):
            if self.enable_dual_path:
                pk_trace = self.extract_trace_and_self_eval(query, "", k_traces=self.k_traces, max_trace_tokens=max_new_tokens)
                ck_trace = self.extract_trace_and_self_eval(query, context, k_traces=self.k_traces, max_trace_tokens=max_new_tokens)
                pk_cand_answer = pk_trace["majority_answer"]
                ck_cand_answer = ck_trace["majority_answer"]
                sem_entropy_pk = float(pk_trace["semantic_entropy"])
                sem_entropy_ck = float(ck_trace["semantic_entropy"])
                if self.detector.is_dual_belief_calibrated and cb_h_q is not None:
                    h_p = cb_h_q / (torch.linalg.norm(cb_h_q) + 1e-12)
                    h_cpk = pk_trace["h_cond"] / (torch.linalg.norm(pk_trace["h_cond"]) + 1e-12)
                    h_cck = ck_trace["h_cond"] / (torch.linalg.norm(ck_trace["h_cond"]) + 1e-12)
                    d_e_tmp, _ = self.detector.compute_dissonance(h_q, h_ctx)
                    sc_t = torch.tensor(
                        [
                            float(d_e_tmp),
                            float(alpha if alpha is not None else 0.0),
                            float(dual_metrics.get("logit_js", 0.0)),
                            float(sem_entropy_pk),
                            float(sem_entropy_ck),
                        ],
                        dtype=torch.float32,
                    )
                    dual_feature_vec = torch.cat([h_p, h_cpk, h_cck, sc_t], dim=0)
            else:
                cb_prompt_s, _, _ = self._build_prompt_and_spans(query, "")
                pk_cand_answer = self._run_greedy_short_answer(cb_prompt_s, max_new_tokens=max_new_tokens)
                ck_cache_tmp = copy.deepcopy(cache)
                try:
                    ck_cand_answer, _ = self._decode_sequence(
                        prefill_out.logits[:, -1, :],
                        attention_mask,
                        ck_cache_tmp,
                        max_new_tokens=max_new_tokens,
                    )
                finally:
                    del ck_cache_tmp

            if self.verifier is not None:
                if ck_cand_answer is not None:
                    suff_res = self.verifier.check_sufficiency(query, ck_cand_answer, passages)
                    nli_suff_entail = float(suff_res["max_entail"])
                if pk_cand_answer is not None:
                    pk_res = self.verifier.check_contradiction_with_pk(query, pk_cand_answer, passages)
                    nli_pk_contradict = float(pk_res["max_contradict"])
                    contradicted_indices = list(pk_res["contradicted_indices"])
                if pk_cand_answer is not None and ck_cand_answer is not None:
                    eq, _ = self.verifier.are_semantically_equivalent(query, pk_cand_answer, ck_cand_answer)
                    answers_equivalent = bool(eq)

                # Optional secondary corroboration when internal PK is weak or contradicted on single source.
                if (
                    self.corroborator is not None
                    and ck_cand_answer
                    and not is_explicit_abstention(ck_cand_answer)
                    and (nli_pk_contradict is not None and nli_pk_contradict >= 0.4 or len(passages) <= 1)
                ):
                    corr = self.corroborator.verify_claim(query, ck_cand_answer, source_context=context)
                    if corr["num_external"] > 0 and corr["external_contradict"] > 0.65:
                        nli_pk_contradict = max(nli_pk_contradict or 0.0, float(corr["external_contradict"]))

        decision = self.detector.route(
            h_q,
            h_ctx,
            has_context=has_context,
            alpha=alpha,
            v_steer_align=v_steer_align,
            cb_entropy=dual_metrics.get("cb_entropy"),
            rag_entropy=dual_metrics.get("rag_entropy"),
            logit_js=dual_metrics.get("logit_js"),
            top1_agree=dual_metrics.get("top1_agree"),
            nli_suff_entail=nli_suff_entail,
            nli_pk_contradict=nli_pk_contradict,
            sem_entropy_pk=sem_entropy_pk,
            sem_entropy_ck=sem_entropy_ck,
            answers_equivalent=answers_equivalent,
            h_q_param=cb_h_q,
            dual_feature_vec=dual_feature_vec,
        )

        # Case 3: Immediate prefill exit / C00 abstention (0 decode tokens, 100% decode FLOPs saved).
        if decision.action == TriStateAction.EARLY_EXIT:
            del prefill_out
            del cache
            return {
                "action": decision.action.value,
                "answer": "",
                "abstained": True,
                "zero_decode_abstained": True,
                "verbal_abstained": False,
                "prompt_tokens": seq_len,
                "decode_tokens": 0,
                "flops_saved": "100%",
                "latency_ms": (time.perf_counter() - t0) * 1000.0,
                "decision": decision.to_dict(),
                "context_span": ctx_tok_span,
                "query_span": q_tok_span,
            }

        use_decoupled_pk = (
            self.decouple_pk_steer if decouple_pk_steer_override is None else bool(decouple_pk_steer_override)
        )
        # Case 2: STEER / C10 PK Truth Override.
        if decision.action == TriStateAction.STEER and has_context:
            if use_decoupled_pk and steering_scale_override is None:
                del prefill_out
                del cache
                if pk_cand_answer is not None and self.enable_dual_path:
                    ans_pk = "" if is_explicit_abstention(pk_cand_answer) else pk_cand_answer
                    v_abst = bool(pk_cand_answer) and is_explicit_abstention(pk_cand_answer)
                    return {
                        "action": decision.action.value,
                        "answer": "" if v_abst else ans_pk,
                        "abstained": v_abst,
                        "zero_decode_abstained": False,
                        "verbal_abstained": v_abst,
                        "prompt_tokens": seq_len,
                        "decode_tokens": 0,
                        "flops_saved": "100%",
                        "latency_ms": (time.perf_counter() - t0) * 1000.0,
                        "decision": decision.to_dict(),
                        "context_span": ctx_tok_span,
                        "query_span": q_tok_span,
                    }

                # Pure context-free PK decode from closed-book prompt (0% distractor echo guarantee).
                if cb_enc is None:
                    _, _, cb_enc = self.extract_closed_book_state(query)
                cb_cache = DynamicCache()
                cb_ids_dev = cb_enc["input_ids"].to(device)
                cb_mask_dev = cb_enc["attention_mask"].to(device)
                try:
                    cb_out = self.model(
                        input_ids=cb_ids_dev,
                        attention_mask=cb_mask_dev,
                        cache=cb_cache,
                        use_cache=True,
                    )
                    answer_text, decode_count = self._decode_sequence(
                        cb_out.logits[:, -1, :],
                        cb_mask_dev,
                        cb_cache,
                        max_new_tokens=max_new_tokens,
                    )
                finally:
                    del cb_cache
                v_abst = bool(answer_text) and is_explicit_abstention(answer_text)
                return {
                    "action": decision.action.value,
                    "answer": answer_text,
                    "abstained": v_abst,
                    "zero_decode_abstained": False,
                    "verbal_abstained": v_abst,
                    "prompt_tokens": seq_len,
                    "decode_tokens": decode_count,
                    "flops_saved": "0%" if decode_count > 0 else "100%",
                    "latency_ms": (time.perf_counter() - t0) * 1000.0,
                    "decision": decision.to_dict(),
                    "context_span": ctx_tok_span,
                    "query_span": q_tok_span,
                }

            # Passage-scoped KV patching + multi-token Inverse-CAD (when explicitly sweeping scale or legacy KV steer).
            assert ctx_tok_span is not None
            applied_scale = (
                float(steering_scale_override)
                if steering_scale_override is not None
                else max(decision.steering_scale, self.patcher.steering_scale * 0.75)
            )
            raw_cache: DynamicCache | None = None
            raw_next_logits: torch.Tensor | None = None
            raw_mask_dev: torch.Tensor | None = None
            cb_cache = None
            cb_mask_dev = None
            cb_next_logits: torch.Tensor | None = None
            cad_weight = 0.0

            if self.contrastive_decode_weight > 0.0 and cb_enc is not None:
                raw_cache = copy.deepcopy(cache)
                raw_next_logits = raw_rag_logits_0
                raw_mask_dev = attention_mask

            target_slices: list[tuple[int, int]] = []
            if contradicted_indices and len(passages) > 1:
                p_spans = self._find_passage_token_spans(prompt, passages)
                target_slices = [p_spans[i] for i in contradicted_indices if i < len(p_spans) and p_spans[i] is not None]
            if not target_slices:
                target_slices = [ctx_tok_span]

            for s_start, s_end in target_slices:
                self.patcher.patch_kv_cache(
                    cache,
                    context_start=s_start,
                    context_end=s_end,
                    v_steer=self.v_steer,
                    steering_scale=applied_scale,
                )

            next_logits = prefill_out.logits[:, -1, :]
            if ctx_tok_span[1] < seq_len:
                cache.crop(-1)
                step_out = self.model(
                    input_ids=input_ids[:, -1:],
                    attention_mask=attention_mask,
                    cache=cache,
                    use_cache=True,
                )
                next_logits = step_out.logits[:, -1, :]

            if self.contrastive_decode_weight > 0.0 and cb_enc is not None:
                cb_cache = DynamicCache()
                cb_ids_dev = cb_enc["input_ids"].to(device)
                cb_mask_dev = cb_enc["attention_mask"].to(device)
                cb_prefill = self.model(
                    input_ids=cb_ids_dev,
                    attention_mask=cb_mask_dev,
                    cache=cb_cache,
                    use_cache=True,
                )
                cb_next_logits = cb_prefill.logits[:, -1, :]
                cad_weight = min(0.85, float(self.contrastive_decode_weight))

            try:
                answer_text, decode_count = self._decode_sequence(
                    next_logits,
                    attention_mask,
                    cache,
                    max_new_tokens=max_new_tokens,
                    cb_next_logits=cb_next_logits,
                    cb_mask=cb_mask_dev,
                    cb_cache=cb_cache,
                    raw_next_logits=raw_next_logits,
                    raw_mask=raw_mask_dev,
                    raw_cache=raw_cache,
                    cad_weight=cad_weight,
                )
            finally:
                if cb_cache is not None:
                    del cb_cache
                if raw_cache is not None:
                    del raw_cache
                del cache

            v_abst = bool(answer_text) and is_explicit_abstention(answer_text)
            return {
                "action": decision.action.value,
                "answer": answer_text,
                "abstained": v_abst,
                "zero_decode_abstained": False,
                "verbal_abstained": v_abst,
                "prompt_tokens": seq_len,
                "decode_tokens": decode_count,
                "flops_saved": "0%" if decode_count > 0 else "100%",
                "latency_ms": (time.perf_counter() - t0) * 1000.0,
                "decision": decision.to_dict(),
                "context_span": ctx_tok_span,
                "query_span": q_tok_span,
            }

        # Case 1: GROUNDED (C01 / C11 Consensus / Unsteered).
        if ck_cand_answer is not None:
            del cache
            answer_text = ck_cand_answer
            decode_count = len(self.tokenizer(answer_text, add_special_tokens=False).input_ids) if answer_text else 0
        else:
            try:
                answer_text, decode_count = self._decode_sequence(
                    prefill_out.logits[:, -1, :],
                    attention_mask,
                    cache,
                    max_new_tokens=max_new_tokens,
                )
            finally:
                del cache

        v_abst = bool(answer_text) and is_explicit_abstention(answer_text)
        return {
            "action": decision.action.value,
            "answer": answer_text,
            "abstained": v_abst,
            "zero_decode_abstained": False,
            "verbal_abstained": v_abst,
            "prompt_tokens": seq_len,
            "decode_tokens": decode_count,
            "flops_saved": "0%" if decode_count > 0 else "100%",
            "latency_ms": (time.perf_counter() - t0) * 1000.0,
            "decision": decision.to_dict(),
            "context_span": ctx_tok_span,
            "query_span": q_tok_span,
        }
