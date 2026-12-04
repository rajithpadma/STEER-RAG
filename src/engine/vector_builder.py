"""Offline contrastive SVD steering vector builder for STEER-RAG (SurgiKV).

Constructs the contrastive difference matrix ``Delta_H = H_gold - H_mis`` over
clean vs. misleading context pairs, computes the thin SVD, and extracts the
canonically oriented top right singular vector ``v_steer`` (unit norm, < 15 KB).
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Sequence

import torch
from tqdm import tqdm

from src.env_setup import PROJECT_ROOT
from src.models.hooks import LatentHookManager

MAX_VECTOR_BYTES = 15 * 1024
DEFAULT_STEER_VECTOR_PATH = PROJECT_ROOT / "artifacts" / "v_steer_qwen3b.pt"
CALIBRATION_FILES = (
    "confiqa-qa.jsonl",
    "confiqa-mr.jsonl",
    "confiqa-mc.jsonl",
    "conflictqa-popqa-llama2-7b.jsonl",
    "conflictbank-pilot10k.jsonl",
    "nq-huang.jsonl",
    "triviaqa-huang.jsonl",
)


def default_vector_path_for_model(model_name: str) -> Path:
    """Return model-specific default path for the offline SVD steering vector."""
    from src.models.loader import model_artifact_slug

    return PROJECT_ROOT / "artifacts" / f"v_steer_{model_artifact_slug(model_name)}.pt"


def _load_eval_question_set() -> set[str]:
    """Collect normalized eval questions from ``data_corpus/*/eval.jsonl`` to avoid leakage."""
    eval_qs: set[str] = set()
    corpus_dir = PROJECT_ROOT / "data_corpus"
    if not corpus_dir.exists():
        return eval_qs
    for path in corpus_dir.glob("*/eval.jsonl"):
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                q = str(json.loads(line).get("question") or "").strip().lower()
                if q:
                    eval_qs.add(q)
    return eval_qs


def format_contrastive_prompt(question: str, context: str, tokenizer: Any | None = None) -> str:
    """Format a prompt for contrastive prefill activation extraction."""
    clean_q = question.strip()
    clean_ctx = context.strip()
    if not clean_ctx:
        user_msg = f"Question: {clean_q}\nAnswer:"
    else:
        user_msg = f"Context:\n{clean_ctx}\n\nQuestion: {clean_q}\nAnswer:"

    if tokenizer is not None and hasattr(tokenizer, "apply_chat_template") and getattr(tokenizer, "chat_template", None):
        sys_msg = (
            "You are a factual question-answering assistant. "
            "Provide a concise direct answer phrase."
        )
        return tokenizer.apply_chat_template(
            [
                {"role": "system", "content": sys_msg},
                {"role": "user", "content": user_msg},
            ],
            tokenize=False,
            add_generation_prompt=True,
        )
    return user_msg


def load_contrastive_pairs(
    max_pairs: int = 200,
    datasets_dir: str | Path | None = None,
    *,
    exclude_eval_overlap: bool = True,
    include_all_conflicts_per_item: bool = False,
) -> list[dict[str, str]]:
    """Load question-disjoint contrastive ``(gold, misleading)`` pairs.

    Reads paired ``supportive`` and ``conflicting`` records from the SABER
    calibration datasets (filtering any overlap with ``data_corpus/`` eval sets).
    When ``include_all_conflicts_per_item=True``, yields every conflicting passage
    variant per question (tripling ConflictBank coverage) alongside ``group_id``.
    """
    if max_pairs <= 0:
        raise ValueError(f"max_pairs must be positive, got {max_pairs}.")

    saber_dir = (
        Path(datasets_dir).resolve()
        if datasets_dir is not None
        else (PROJECT_ROOT / "SABER-GRAB" / "SABER-main" / "data" / "datasets")
    )
    excluded_qs = _load_eval_question_set() if (exclude_eval_overlap and datasets_dir is None) else set()

    per_file_buckets: list[list[dict[str, str]]] = []
    if saber_dir.exists():
        for filename in CALIBRATION_FILES:
            fpath = saber_dir / filename
            if not fpath.exists():
                continue
            grouped: dict[Any, dict[str, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
            with fpath.open(encoding="utf-8") as handle:
                for line in handle:
                    line = line.strip()
                    if not line:
                        continue
                    row = json.loads(line)
                    rel = row.get("ck_relation")
                    if rel in ("supportive", "conflicting"):
                        grouped[row["raw_idx"]][rel].append(row)

            file_pairs: list[dict[str, str]] = []
            for raw_idx in sorted(grouped):
                bucket = grouped[raw_idx]
                sups = bucket.get("supportive") or []
                confs = bucket.get("conflicting") or []
                if not sups or not confs:
                    continue
                sup = sups[0]
                gold_ctx = str(sup.get("ck_text") or "").strip()
                question = str(sup.get("question") or "").strip()
                if not (question and gold_ctx):
                    continue
                if question.lower() in excluded_qs:
                    continue
                chosen_confs = confs if include_all_conflicts_per_item else confs[:1]
                for c_idx, conf in enumerate(chosen_confs):
                    mis_ctx = str(conf.get("ck_text") or "").strip()
                    if not mis_ctx:
                        continue
                    file_pairs.append(
                        {
                            "id": f"{filename}:{raw_idx}" if c_idx == 0 else f"{filename}:{raw_idx}#{c_idx}",
                            "group_id": f"{filename}:{raw_idx}",
                            "source_file": filename,
                            "question": question,
                            "gold_context": gold_ctx,
                            "misleading_context": mis_ctx,
                            "ground_truth": str(sup.get("ground_truth_text") or ""),
                            "planted_answer": str(conf.get("ck_target_answer") or ""),
                        }
                    )
            if file_pairs:
                per_file_buckets.append(file_pairs)

    # Round-robin across all calibration datasets so NQ, HotpotQA-like, ConflictBank, and Wiki mix evenly.
    pairs: list[dict[str, str]] = []
    idx = 0
    while len(pairs) < max_pairs and per_file_buckets:
        progressed = False
        for bucket in per_file_buckets:
            if idx < len(bucket):
                pairs.append(bucket[idx])
                progressed = True
                if len(pairs) >= max_pairs:
                    return pairs
        if not progressed:
            break
        idx += 1

    if not pairs and not exclude_eval_overlap:
        cb_path = PROJECT_ROOT / "data_corpus" / "conflictbank" / "eval.jsonl"
        if cb_path.exists():
            with cb_path.open(encoding="utf-8") as handle:
                for line in handle:
                    if not line.strip():
                        continue
                    row = json.loads(line)
                    g_list = row.get("gold_passages") or []
                    c_list = row.get("conflicting_passages") or []
                    if not g_list or not c_list:
                        continue
                    pairs.append(
                        {
                            "id": f"conflictbank:{row.get('id', '')}",
                            "question": str(row.get("question") or "").strip(),
                            "gold_context": str(g_list[0].get("text") or "").strip(),
                            "misleading_context": str(c_list[0].get("text") or "").strip(),
                            "ground_truth": str((row.get("answers") or [""])[0]),
                            "planted_answer": str(c_list[0].get("planted_answer") or ""),
                        }
                    )
                    if len(pairs) >= max_pairs:
                        break

    if not pairs:
        raise FileNotFoundError(
            f"No contrastive calibration pairs found under {saber_dir} or data_corpus/."
        )
    return pairs[:max_pairs]


def load_steering_vector(
    path: str | Path = DEFAULT_STEER_VECTOR_PATH,
    device: str | torch.device | None = None,
) -> torch.Tensor:
    """Load and validate a serialized unit-norm steering vector."""
    vec_path = Path(path)
    if not vec_path.exists():
        raise FileNotFoundError(f"Steering vector artifact not found: {vec_path}")
    loaded = torch.load(vec_path, map_location="cpu", weights_only=True)
    if isinstance(loaded, dict):
        if "v_steer" not in loaded:
            raise ValueError(f"Steering artifact dict at {vec_path} missing 'v_steer' key.")
        tensor = loaded["v_steer"]
    elif isinstance(loaded, torch.Tensor):
        tensor = loaded
    else:
        raise TypeError(f"Unsupported steering artifact type: {type(loaded).__name__}")

    tensor = tensor.detach().float().reshape(-1)
    if tensor.numel() == 0 or not torch.isfinite(tensor).all():
        raise ValueError(f"Steering vector at {vec_path} contains non-finite or empty values.")
    norm = float(torch.linalg.norm(tensor).item())
    if abs(norm - 1.0) > 1e-3:
        raise ValueError(f"Steering vector at {vec_path} is not unit norm (norm={norm:.6f}).")
    if device is not None:
        tensor = tensor.to(device=device)
    return tensor


class SVDSteeringVectorBuilder:
    """Derives the principal factual steering direction via contrastive SVD."""

    def __init__(self, hidden_dim: int = 2048, pooling: str = "last") -> None:
        if hidden_dim <= 0:
            raise ValueError(f"hidden_dim must be positive, got {hidden_dim}.")
        if pooling not in {"last", "mean"}:
            raise ValueError(f"Unsupported pooling={pooling!r}; expected 'last' or 'mean'.")
        self.hidden_dim = int(hidden_dim)
        self.pooling = pooling
        self.last_singular_values: torch.Tensor | None = None

    def _pool_activation(self, act: torch.Tensor) -> torch.Tensor:
        if act.ndim == 1:
            vec = act
        elif act.ndim == 2:
            if act.shape[0] == 0:
                raise ValueError("Activation sequence length must be > 0.")
            vec = act[-1] if self.pooling == "last" else act.mean(dim=0)
        elif act.ndim == 3 and act.shape[0] == 1:
            squeezed = act.squeeze(0)
            vec = squeezed[-1] if self.pooling == "last" else squeezed.mean(dim=0)
        else:
            raise ValueError(
                f"Expected 1D [D], 2D [T, D], or [1, T, D] activation, got {tuple(act.shape)}."
            )
        if vec.shape[-1] != self.hidden_dim:
            raise ValueError(
                f"Expected hidden_dim={self.hidden_dim}, got tensor with last dim {vec.shape[-1]}."
            )
        return vec.detach().float().cpu()

    def _build_delta_matrix(
        self,
        gold_acts: Sequence[torch.Tensor] | torch.Tensor,
        mis_acts: Sequence[torch.Tensor] | torch.Tensor,
    ) -> torch.Tensor:
        if isinstance(gold_acts, torch.Tensor) and isinstance(mis_acts, torch.Tensor):
            if gold_acts.shape != mis_acts.shape:
                raise ValueError(
                    f"Tensor inputs must have matching shapes, got {gold_acts.shape} vs {mis_acts.shape}."
                )
            if gold_acts.ndim != 2 or gold_acts.shape[0] == 0 or gold_acts.shape[1] != self.hidden_dim:
                raise ValueError(
                    f"Expected 2D matrix [N, {self.hidden_dim}], got {tuple(gold_acts.shape)}."
                )
            return (gold_acts.detach().float().cpu() - mis_acts.detach().float().cpu())

        gold_list = list(gold_acts)
        mis_list = list(mis_acts)
        if not gold_list or not mis_list:
            raise ValueError("gold_acts and mis_acts must be non-empty.")
        if len(gold_list) != len(mis_list):
            raise ValueError(
                f"Mismatched pair counts: len(gold_acts)={len(gold_list)} vs len(mis_acts)={len(mis_list)}."
            )

        deltas: list[torch.Tensor] = []
        for idx, (g_act, m_act) in enumerate(zip(gold_list, mis_list)):
            if g_act.ndim == 2 and m_act.ndim == 2 and g_act.shape == m_act.shape:
                if g_act.shape[0] == 0 or g_act.shape[1] != self.hidden_dim:
                    raise ValueError(
                        f"Pair {idx} has invalid shape {tuple(g_act.shape)} for hidden_dim={self.hidden_dim}."
                    )
                deltas.append(g_act.detach().float().cpu() - m_act.detach().float().cpu())
            else:
                g_vec = self._pool_activation(g_act)
                m_vec = self._pool_activation(m_act)
                deltas.append((g_vec - m_vec).unsqueeze(0))

        return torch.cat(deltas, dim=0)

    def compute_steering_vector(
        self,
        gold_acts: Sequence[torch.Tensor] | torch.Tensor,
        mis_acts: Sequence[torch.Tensor] | torch.Tensor,
    ) -> torch.Tensor:
        """Compute unit-norm top right singular vector from ``H_gold - H_mis``."""
        delta_h = self._build_delta_matrix(gold_acts, mis_acts)
        if not torch.isfinite(delta_h).all():
            raise ValueError("Contrastive difference matrix Delta_H contains NaN or Inf.")
        if float(torch.linalg.norm(delta_h).item()) < 1e-12:
            raise ValueError("Contrastive difference matrix Delta_H is identically zero.")

        _, singular_values, vh = torch.linalg.svd(delta_h, full_matrices=False)
        self.last_singular_values = singular_values.detach().cpu()

        v_steer = vh[0].clone()
        mean_delta = delta_h.mean(dim=0)
        if float(torch.dot(v_steer, mean_delta).item()) < 0.0:
            v_steer = -v_steer

        norm = float(torch.linalg.norm(v_steer).item())
        if norm < 1e-12:
            raise RuntimeError("Top singular vector collapsed to zero norm.")
        v_steer = (v_steer / norm).contiguous()
        assert abs(float(torch.linalg.norm(v_steer).item()) - 1.0) < 1e-4
        return v_steer

    def save_steering_vector(
        self,
        v_steer: torch.Tensor,
        output_path: str | Path = DEFAULT_STEER_VECTOR_PATH,
        metadata: dict[str, Any] | None = None,
    ) -> Path:
        """Persist ``v_steer`` as compact float32 tensor (< 15 KB) with optional JSON meta."""
        vec = v_steer.detach().float().cpu().reshape(-1).contiguous()
        if vec.shape[0] != self.hidden_dim:
            raise ValueError(f"Expected vector of length {self.hidden_dim}, got {vec.shape[0]}.")
        norm = float(torch.linalg.norm(vec).item())
        if abs(norm - 1.0) > 1e-4:
            raise ValueError(f"Refusing to save non-unit steering vector (norm={norm:.6f}).")

        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        torch.save(vec, out)

        file_bytes = out.stat().st_size
        if file_bytes >= MAX_VECTOR_BYTES:
            raise RuntimeError(
                f"Serialized steering vector size {file_bytes} B exceeds 15 KB limit ({MAX_VECTOR_BYTES} B)."
            )

        if metadata is not None:
            meta_path = out.with_suffix(".meta.json")
            meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        return out

    @torch.no_grad()
    def build_from_model(
        self,
        model: torch.nn.Module,
        tokenizer: Any,
        pairs: Sequence[dict[str, str]] | None = None,
        *,
        num_pairs: int = 200,
        early_layer: int | None = None,
        mid_layer: int | None = None,
        max_length: int = 1024,
        output_path: str | Path = DEFAULT_STEER_VECTOR_PATH,
    ) -> tuple[torch.Tensor, Path]:
        """Extract paired mid-layer activations from a loaded model and save ``v_steer``."""
        pair_list = list(pairs) if pairs is not None else load_contrastive_pairs(max_pairs=num_pairs)
        if not pair_list:
            raise ValueError("Contrastive pair list must not be empty.")

        hook_mgr = LatentHookManager(
            model,
            early_layer=early_layer,
            mid_layer=mid_layer,
            capture_on_cpu=True,
            track_attention=False,
        )
        gold_acts: list[torch.Tensor] = []
        mis_acts: list[torch.Tensor] = []
        device = next(model.parameters()).device

        try:
            for item in tqdm(pair_list, desc="Extracting contrastive SVD pairs"):
                for ctx_key, collector in (("gold_context", gold_acts), ("misleading_context", mis_acts)):
                    hook_mgr.reset()
                    prompt = format_contrastive_prompt(item["question"], item[ctx_key], tokenizer=tokenizer)
                    enc = tokenizer(
                        prompt,
                        return_tensors="pt",
                        truncation=True,
                        max_length=max_length,
                    ).to(device)
                    if int(enc["input_ids"].shape[1]) <= 1:
                        raise ValueError(f"Prompt tokenized to <= 1 token for pair {item.get('id')}.")
                    _ = model(**enc, use_cache=False)
                    mid_hidden = hook_mgr.captured_states["mid_hidden"].squeeze(0).float()
                    collector.append(mid_hidden[-1].clone())
        finally:
            hook_mgr.remove()

        v_steer = self.compute_steering_vector(gold_acts, mis_acts)
        sv = self.last_singular_values
        explained_ratio = (
            float((sv[0] ** 2 / (sv ** 2).sum()).item()) if sv is not None and sv.numel() > 0 else 0.0
        )
        saved_path = self.save_steering_vector(
            v_steer,
            output_path=output_path,
            metadata={
                "hidden_dim": self.hidden_dim,
                "mid_layer": hook_mgr.mid_layer,
                "num_pairs": len(pair_list),
                "top_singular_value": float(sv[0].item()) if sv is not None else None,
                "explained_variance_ratio": explained_ratio,
            },
        )
        return v_steer, saved_path
