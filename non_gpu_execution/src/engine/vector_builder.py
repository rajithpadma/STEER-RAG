"""Offline contrastive SVD steering vector builder for non_gpu_execution."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Sequence

import torch
from tqdm import tqdm

from src.env_setup import NON_GPU_ROOT, WORKSPACE_ROOT
from src.models.hooks import LatentHookManager

MAX_VECTOR_BYTES = 15 * 1024
DEFAULT_STEER_VECTOR_PATH = NON_GPU_ROOT / "artifacts" / "v_steer_qwen05b.pt"
CALIBRATION_FILES = (
    "confiqa-qa.jsonl",
    "confiqa-mr.jsonl",
    "confiqa-mc.jsonl",
    "conflictqa-popqa-llama2-7b.jsonl",
    "nq-huang.jsonl",
    "triviaqa-huang.jsonl",
)


def format_contrastive_prompt(question: str, context: str) -> str:
    clean_q = question.strip()
    clean_ctx = context.strip()
    if not clean_ctx:
        return f"Question: {clean_q}\nAnswer:"
    return f"Context:\n{clean_ctx}\n\nQuestion: {clean_q}\nAnswer:"


def load_contrastive_pairs(
    max_pairs: int = 200,
    datasets_dir: str | Path | None = None,
) -> list[dict[str, str]]:
    """Load up to ``max_pairs`` question-disjoint supportive/conflicting pairs."""
    if max_pairs <= 0:
        raise ValueError(f"max_pairs must be positive, got {max_pairs}.")

    saber_dir = (
        Path(datasets_dir).resolve()
        if datasets_dir is not None
        else (WORKSPACE_ROOT / "SABER-GRAB" / "SABER-main" / "data" / "datasets")
    )

    pairs: list[dict[str, str]] = []
    if saber_dir.exists():
        for filename in CALIBRATION_FILES:
            fpath = saber_dir / filename
            if not fpath.exists():
                continue
            grouped: dict[Any, dict[str, dict[str, Any]]] = defaultdict(dict)
            with fpath.open(encoding="utf-8") as handle:
                for line in handle:
                    line = line.strip()
                    if not line:
                        continue
                    row = json.loads(line)
                    rel = row.get("ck_relation")
                    if rel in ("supportive", "conflicting") and rel not in grouped[row["raw_idx"]]:
                        grouped[row["raw_idx"]][rel] = row

            for raw_idx in sorted(grouped):
                bucket = grouped[raw_idx]
                if "supportive" not in bucket or "conflicting" not in bucket:
                    continue
                sup = bucket["supportive"]
                conf = bucket["conflicting"]
                gold_ctx = str(sup.get("ck_text") or "").strip()
                mis_ctx = str(conf.get("ck_text") or "").strip()
                question = str(sup.get("question") or "").strip()
                if not (question and gold_ctx and mis_ctx):
                    continue
                pairs.append(
                    {
                        "id": f"{filename}:{raw_idx}",
                        "question": question,
                        "gold_context": gold_ctx,
                        "misleading_context": mis_ctx,
                        "ground_truth": str(sup.get("ground_truth_text") or ""),
                        "planted_answer": str(conf.get("ck_target_answer") or ""),
                    }
                )
                if len(pairs) >= max_pairs:
                    return pairs

    if len(pairs) < max_pairs:
        cb_path = WORKSPACE_ROOT / "data_corpus" / "conflictbank" / "eval.jsonl"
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
) -> torch.Tensor:
    vec_path = Path(path)
    if not vec_path.exists():
        raise FileNotFoundError(f"Steering vector artifact not found: {vec_path}")
    loaded = torch.load(vec_path, map_location="cpu", weights_only=True)
    tensor = loaded["v_steer"] if isinstance(loaded, dict) else loaded
    tensor = tensor.detach().float().reshape(-1)
    if tensor.numel() == 0 or not torch.isfinite(tensor).all():
        raise ValueError(f"Invalid steering vector at {vec_path}.")
    norm = float(torch.linalg.norm(tensor).item())
    if abs(norm - 1.0) > 1e-3:
        raise ValueError(f"Steering vector at {vec_path} is not unit norm (norm={norm:.6f}).")
    return tensor


class SVDSteeringVectorBuilder:
    """Extracts unit-norm contrastive steering vector via SVD on ``H_gold - H_mis``."""

    def __init__(self, hidden_dim: int = 896, pooling: str = "last") -> None:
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
                raise ValueError(f"Shape mismatch: {gold_acts.shape} vs {mis_acts.shape}.")
            if gold_acts.ndim != 2 or gold_acts.shape[0] == 0 or gold_acts.shape[1] != self.hidden_dim:
                raise ValueError(f"Expected [N, {self.hidden_dim}], got {tuple(gold_acts.shape)}.")
            return gold_acts.detach().float().cpu() - mis_acts.detach().float().cpu()

        gold_list = list(gold_acts)
        mis_list = list(mis_acts)
        if not gold_list or not mis_list:
            raise ValueError("gold_acts and mis_acts must be non-empty.")
        if len(gold_list) != len(mis_list):
            raise ValueError(f"Mismatched pair counts: {len(gold_list)} vs {len(mis_list)}.")

        deltas: list[torch.Tensor] = []
        for idx, (g_act, m_act) in enumerate(zip(gold_list, mis_list)):
            if g_act.ndim == 2 and m_act.ndim == 2 and g_act.shape == m_act.shape:
                if g_act.shape[0] == 0 or g_act.shape[1] != self.hidden_dim:
                    raise ValueError(f"Pair {idx} has invalid shape {tuple(g_act.shape)}.")
                deltas.append(g_act.detach().float().cpu() - m_act.detach().float().cpu())
            else:
                deltas.append((self._pool_activation(g_act) - self._pool_activation(m_act)).unsqueeze(0))
        return torch.cat(deltas, dim=0)

    def compute_steering_vector(
        self,
        gold_acts: Sequence[torch.Tensor] | torch.Tensor,
        mis_acts: Sequence[torch.Tensor] | torch.Tensor,
    ) -> torch.Tensor:
        delta_h = self._build_delta_matrix(gold_acts, mis_acts)
        if not torch.isfinite(delta_h).all():
            raise ValueError("Delta_H contains NaN or Inf.")
        if float(torch.linalg.norm(delta_h).item()) < 1e-12:
            raise ValueError("Delta_H is identically zero.")

        _, singular_values, vh = torch.linalg.svd(delta_h, full_matrices=False)
        self.last_singular_values = singular_values.detach().cpu()

        v_steer = vh[0].clone()
        if float(torch.dot(v_steer, delta_h.mean(dim=0)).item()) < 0.0:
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
        vec = v_steer.detach().float().cpu().reshape(-1).contiguous()
        if vec.shape[0] != self.hidden_dim:
            raise ValueError(f"Expected length {self.hidden_dim}, got {vec.shape[0]}.")
        norm = float(torch.linalg.norm(vec).item())
        if abs(norm - 1.0) > 1e-4:
            raise ValueError(f"Non-unit steering vector (norm={norm:.6f}).")

        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        torch.save(vec, out)
        size_bytes = out.stat().st_size
        if size_bytes >= MAX_VECTOR_BYTES:
            raise RuntimeError(f"Vector size {size_bytes} B exceeds 15 KB ({MAX_VECTOR_BYTES} B).")
        if metadata is not None:
            out.with_suffix(".meta.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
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
        max_length: int = 384,
        output_path: str | Path = DEFAULT_STEER_VECTOR_PATH,
    ) -> tuple[torch.Tensor, Path]:
        pair_list = list(pairs) if pairs is not None else load_contrastive_pairs(max_pairs=num_pairs)
        hook_mgr = LatentHookManager(
            model,
            early_layer=early_layer,
            mid_layer=mid_layer,
            track_attention=False,
        )
        gold_acts: list[torch.Tensor] = []
        mis_acts: list[torch.Tensor] = []

        try:
            for item in tqdm(pair_list, desc="CPU SVD contrastive pairs"):
                for ctx_key, collector in (("gold_context", gold_acts), ("misleading_context", mis_acts)):
                    hook_mgr.reset()
                    prompt = format_contrastive_prompt(item["question"], item[ctx_key])
                    enc = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=max_length)
                    if int(enc["input_ids"].shape[1]) <= 1:
                        raise ValueError(f"Prompt too short for pair {item.get('id')}.")
                    _ = model(**enc, use_cache=False)
                    collector.append(hook_mgr.captured_states["mid_hidden"][0, -1, :].float().cpu())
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
