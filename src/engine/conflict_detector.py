"""Latent Dissonance, Calibrated 3-Class Gate, and 4-Cell Dual-Belief Arbiter for STEER-RAG.

Supports:
1. Energy-Based Latent Dissonance ``D_E = 1 - CosSim(h_q, h_ctx)``.
2. Closed-book Parametric Familiarity Probe ``W_p`` with ``StratifiedGroupKFold``.
3. Contextual Dissonance Probe ``W_c`` (2-class or 3-class: GROUNDED / CONFLICT / UNANSWERABLE)
   featuring PCA subspace compression, standardized behavioral/NLI scalars,
   equal Grounded vs. Non-Grounded sample weighting, Platt temperature scaling,
   and decoupled thresholds (``tau_unans`` vs. ``tau_qc``).
4. Dual Ground-Truth-Aligned Belief Estimators (``p_PK``, ``p_CK``) driving a
   Conformal Risk-Controlled 4-cell policy (``C11``, ``C01``, ``C10``, ``C00``).
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold, StratifiedKFold

from src.env_setup import PROJECT_ROOT

DEFAULT_DETECTOR_ARTIFACT = PROJECT_ROOT / "artifacts" / "conflict_gate_qwen3b.pt"
CONFLICT_SCALAR_DIM = 4       # [d_e, e_proj, alpha, v_steer_align]
DUAL_CONFLICT_SCALAR_DIM = 8  # + [cb_entropy, rag_entropy, logit_js, top1_agree]
FULL_CONFLICT_SCALAR_DIM = 12 # + [nli_suff_entail, nli_pk_contradict, sem_entropy_pk, sem_entropy_ck]
_VALID_SCALAR_DIMS = (CONFLICT_SCALAR_DIM, DUAL_CONFLICT_SCALAR_DIM, FULL_CONFLICT_SCALAR_DIM)


def default_detector_path_for_model(model_name: str) -> Path:
    """Return model-specific default path for the calibrated conflict gate."""
    from src.models.loader import model_artifact_slug

    return PROJECT_ROOT / "artifacts" / f"conflict_gate_{model_artifact_slug(model_name)}.pt"


class TriStateAction(str, Enum):
    """Calibrated routing actions for STEER-RAG."""

    GROUNDED = "GROUNDED"
    STEER = "STEER"
    EARLY_EXIT = "EARLY_EXIT"


@dataclass(frozen=True)
class GateDecision:
    """Structured routing output produced after prefill and optional verification."""

    action: TriStateAction
    d_e: float
    p_param: float
    e_proj: float
    alpha: float | None
    steering_scale: float
    p_conflict: float | None = None
    p_qc: float | None = None
    p_q0: float | None = None
    logit_js: float | None = None
    cell: str | None = None
    p_pk: float | None = None
    p_ck: float | None = None
    abstain_reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize decision metrics to plain Python primitives."""
        return {
            "action": self.action.value,
            "d_e": self.d_e,
            "p_param": self.p_param,
            "p_conflict": self.p_conflict,
            "p_qc": self.p_qc,
            "p_q0": self.p_q0,
            "logit_js": self.logit_js,
            "e_proj": self.e_proj,
            "alpha": self.alpha,
            "steering_scale": self.steering_scale,
            "cell": self.cell,
            "p_pk": self.p_pk,
            "p_ck": self.p_ck,
            "abstain_reason": self.abstain_reason,
        }


class DualBeliefMLP(nn.Module):
    """Lightweight side-specific belief predictor predicting P(side answer == gold)."""

    def __init__(self, input_dim: int, hidden_sizes: tuple[int, int] = (256, 128), dropout: float = 0.2) -> None:
        super().__init__()
        h1, h2 = int(hidden_sizes[0]), int(hidden_sizes[1])
        self.net = nn.Sequential(
            nn.Linear(int(input_dim), h1),
            nn.ReLU(),
            nn.Dropout(float(dropout)),
            nn.Linear(h1, h2),
            nn.ReLU(),
            nn.Dropout(float(dropout)),
            nn.Linear(h2, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


def _normalize_1d_state(vec: torch.Tensor, name: str, expected_dim: int) -> torch.Tensor:
    if not isinstance(vec, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor, got {type(vec).__name__}.")
    if vec.ndim == 2 and vec.shape[0] == 1:
        vec = vec.squeeze(0)
    elif vec.ndim != 1:
        raise ValueError(f"{name} must be 1D [D] or [1, D], got {tuple(vec.shape)}.")
    if vec.shape[0] != expected_dim:
        raise ValueError(f"{name} dimension mismatch: expected {expected_dim}, got {vec.shape[0]}.")
    vec_f = vec.detach().float().cpu()
    if not torch.isfinite(vec_f).all():
        raise ValueError(f"{name} contains NaN or Inf values.")
    if float(torch.linalg.norm(vec_f).item()) < 1e-12:
        raise ValueError(f"{name} has zero norm; cannot compute latent dissonance.")
    return vec_f


def _iter_cv_splits(
    x_mat: np.ndarray,
    y: np.ndarray,
    *,
    group_ids: Sequence[Any] | None,
    seed: int,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Build grouped or stratified CV splits ensuring unseen-question evaluation."""
    counts = [int(np.sum(y == c)) for c in sorted(set(y.tolist()))]
    min_class = min(counts) if counts else 0
    if min_class < 2:
        return []
    n_splits = min(5, min_class)
    if group_ids is not None:
        groups_arr = np.asarray(list(group_ids))
        if len(groups_arr) != len(y):
            raise ValueError(f"group_ids length {len(groups_arr)} != len(y)={len(y)}.")
        n_groups = len(set(groups_arr.tolist()))
        if n_groups >= 2:
            eff_splits = min(n_splits, n_groups)
            try:
                sgkf = StratifiedGroupKFold(n_splits=eff_splits, shuffle=True, random_state=seed)
                splits = [(tr, va) for tr, va in sgkf.split(x_mat, y, groups_arr) if len(set(y[tr].tolist())) == len(set(y.tolist()))]
                if len(splits) >= 2:
                    return splits
            except ValueError:
                pass
            gkf = GroupKFold(n_splits=eff_splits)
            splits = [(tr, va) for tr, va in gkf.split(x_mat, y, groups_arr) if len(set(y[tr].tolist())) == len(set(y.tolist()))]
            if len(splits) >= 2:
                return splits

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return list(skf.split(x_mat, y))


def _fit_temperature_scalar(oof_logits: np.ndarray, y: np.ndarray, sample_weight: np.ndarray | None = None) -> float:
    """Optimize positive temperature T minimizing weighted NLL on out-of-fold logits."""
    logits_t = torch.from_numpy(np.asarray(oof_logits, dtype=np.float64))
    y_t = torch.from_numpy(np.asarray(y, dtype=np.int64))
    w_t = (
        torch.from_numpy(np.asarray(sample_weight, dtype=np.float64))
        if sample_weight is not None
        else torch.ones(len(y), dtype=np.float64)
    )
    w_t = w_t / torch.clamp(w_t.sum(), min=1e-12)

    def nll(temp: float) -> float:
        scaled = logits_t / temp
        if scaled.ndim == 1:
            losses = F.binary_cross_entropy_with_logits(scaled, y_t.double(), reduction="none")
        else:
            losses = F.cross_entropy(scaled, y_t, reduction="none")
        return float((losses * w_t).sum().item())

    best_t = 1.0
    best_loss = nll(1.0)
    for cand_t in np.geomspace(0.35, 3.5, 45):
        loss = nll(float(cand_t))
        if loss < best_loss:
            best_loss = loss
            best_t = float(cand_t)
    lo, hi = max(0.25, best_t * 0.7), min(4.0, best_t * 1.4)
    for cand_t in np.linspace(lo, hi, 25):
        loss = nll(float(cand_t))
        if loss < best_loss:
            best_loss = loss
            best_t = float(cand_t)
    return float(best_t)


class LatentConflictDetector:
    """Computes ``D_E``, ``P_param``, calibrated ``W_c``, and 4-cell dual-belief routing."""

    def __init__(
        self,
        hidden_dim: int = 2048,
        *,
        w_p: torch.Tensor | None = None,
        b_p: float = 0.0,
        w_c: torch.Tensor | None = None,
        b_c: float | torch.Tensor | Sequence[float] = 0.0,
        tau_dissonance: float = 0.5,
        tau_param: float = 0.5,
        tau_conflict: float = 0.5,
        tau_unans: float | None = None,
        tau_qc: float | None = None,
        tau_pk: float = 0.5,
        tau_ck: float = 0.5,
        ambiguity_delta: float = 0.10,
        tau_alpha: float = 0.0,
        base_steering_scale: float = 4.5,
        conflict_scalar_dim: int | None = None,
        res_pca_mean: torch.Tensor | None = None,
        res_pca_components: torch.Tensor | None = None,
        scalar_mean: torch.Tensor | None = None,
        scalar_scale: torch.Tensor | None = None,
        conflict_temp: float = 1.0,
        enable_q0_param_floor: bool = False,
        strict_q0_abstain: bool = True,
    ) -> None:
        if hidden_dim <= 0:
            raise ValueError(f"hidden_dim must be positive, got {hidden_dim}.")
        if not (0.0 <= tau_dissonance <= 2.0):
            raise ValueError(f"tau_dissonance must be in [0, 2], got {tau_dissonance}.")
        if not (0.0 <= tau_param <= 1.0):
            raise ValueError(f"tau_param must be in [0, 1], got {tau_param}.")
        if not (0.0 <= tau_conflict <= 1.0):
            raise ValueError(f"tau_conflict must be in [0, 1], got {tau_conflict}.")
        if tau_alpha < 0.0:
            raise ValueError(f"tau_alpha must be non-negative, got {tau_alpha}.")

        self.hidden_dim = int(hidden_dim)
        self.tau_dissonance = float(tau_dissonance)
        self.tau_param = float(tau_param)
        self.tau_conflict = float(tau_conflict)
        self.tau_unans = float(tau_conflict if tau_unans is None else tau_unans)
        self.tau_qc = float(tau_conflict if tau_qc is None else tau_qc)
        self.tau_pk = float(tau_pk)
        self.tau_ck = float(tau_ck)
        self.ambiguity_delta = float(ambiguity_delta)
        self.tau_alpha = float(tau_alpha)
        self.base_steering_scale = float(base_steering_scale)
        self.conflict_temp = float(max(1e-4, conflict_temp))
        self.enable_q0_param_floor = bool(enable_q0_param_floor)
        self.strict_q0_abstain = bool(strict_q0_abstain)

        if w_p is None:
            self.w_p = torch.zeros(self.hidden_dim, dtype=torch.float32)
            self.is_calibrated = False
        else:
            self.w_p = self._validate_vector(w_p, "w_p", self.hidden_dim)
            self.is_calibrated = True
        self.b_p = float(b_p)

        self.res_pca_mean: torch.Tensor | None = (
            res_pca_mean.detach().float().cpu().reshape(-1) if res_pca_mean is not None else None
        )
        self.res_pca_components: torch.Tensor | None = (
            res_pca_components.detach().float().cpu() if res_pca_components is not None else None
        )
        self.scalar_mean: torch.Tensor | None = (
            scalar_mean.detach().float().cpu().reshape(-1) if scalar_mean is not None else None
        )
        self.scalar_scale: torch.Tensor | None = (
            scalar_scale.detach().float().cpu().reshape(-1) if scalar_scale is not None else None
        )

        # Dual belief MLP predictors (calibrated when backbone-specific labels are available).
        self.pk_mlp: DualBeliefMLP | None = None
        self.ck_mlp: DualBeliefMLP | None = None
        self.dual_input_dim: int = 0
        self.dual_feat_mean: torch.Tensor | None = None
        self.dual_feat_scale: torch.Tensor | None = None
        self.is_dual_belief_calibrated: bool = False

        res_width = (
            int(self.res_pca_components.shape[0])
            if self.res_pca_components is not None
            else self.hidden_dim
        )
        inferred_scalar = conflict_scalar_dim if conflict_scalar_dim is not None else CONFLICT_SCALAR_DIM
        if w_c is not None:
            if not isinstance(w_c, torch.Tensor):
                raise TypeError(f"w_c must be a torch.Tensor, got {type(w_c).__name__}.")
            w_c_f = w_c.detach().float().cpu()
            if not torch.isfinite(w_c_f).all():
                raise ValueError("w_c contains non-finite values.")
            if w_c_f.ndim == 1:
                scalar_d = int(w_c_f.shape[0]) - res_width
                if scalar_d not in _VALID_SCALAR_DIMS:
                    raise ValueError(
                        f"w_c length {w_c_f.shape[0]} invalid for residual width={res_width}."
                    )
                self.conflict_scalar_dim = scalar_d
                self.w_c = w_c_f
                self.n_conflict_classes = 2
                self.b_c: float | torch.Tensor = float(
                    b_c.item() if isinstance(b_c, torch.Tensor) else b_c
                )
            elif w_c_f.ndim == 2 and w_c_f.shape[0] == 3:
                scalar_d = int(w_c_f.shape[1]) - res_width
                if scalar_d not in _VALID_SCALAR_DIMS:
                    raise ValueError(
                        f"w_c width {w_c_f.shape[1]} invalid for residual width={res_width}."
                    )
                self.conflict_scalar_dim = scalar_d
                self.w_c = w_c_f
                self.n_conflict_classes = 3
                b_tensor = (
                    b_c.detach().float().cpu().reshape(-1)
                    if isinstance(b_c, torch.Tensor)
                    else torch.tensor(
                        list(b_c) if isinstance(b_c, (list, tuple)) else [0.0, 0.0, 0.0],
                        dtype=torch.float32,
                    )
                )
                if b_tensor.shape[0] != 3:
                    raise ValueError(f"3-class b_c must have length 3, got {b_tensor.shape[0]}.")
                self.b_c = b_tensor
            else:
                raise ValueError(f"Expected 1D or [3, D] w_c, got shape {tuple(w_c_f.shape)}.")
            self.is_conflict_calibrated = True
        else:
            self.conflict_scalar_dim = int(inferred_scalar)
            self.w_c = torch.zeros(self.hidden_dim + self.conflict_scalar_dim, dtype=torch.float32)
            self.b_c = 0.0
            self.n_conflict_classes = 2
            self.is_conflict_calibrated = False

    @property
    def is_multiclass_conflict(self) -> bool:
        """Return True when ``W_c`` predicts 3 classes (GROUNDED / CONFLICT / UNANSWERABLE)."""
        return self.is_conflict_calibrated and self.n_conflict_classes == 3

    @staticmethod
    def _validate_vector(vec: torch.Tensor, name: str, expected_len: int) -> torch.Tensor:
        if not isinstance(vec, torch.Tensor):
            raise TypeError(f"{name} must be a torch.Tensor, got {type(vec).__name__}.")
        flat = vec.detach().float().cpu().reshape(-1)
        if flat.shape[0] != expected_len:
            raise ValueError(f"{name} length {flat.shape[0]} != expected {expected_len}.")
        if not torch.isfinite(flat).all():
            raise ValueError(f"{name} contains non-finite values.")
        return flat

    def compute_dissonance(self, h_q: torch.Tensor, h_ctx: torch.Tensor) -> tuple[float, float]:
        """Compute ``D_E = 1 - CosSim(h_q, h_ctx)`` and normalized projection gap ``E_proj``."""
        q_vec = _normalize_1d_state(h_q, "h_q", self.hidden_dim)
        c_vec = _normalize_1d_state(h_ctx, "h_ctx", self.hidden_dim)

        cos_sim = float(F.cosine_similarity(q_vec.unsqueeze(0), c_vec.unsqueeze(0)).clamp(-1.0, 1.0).item())
        d_e = 1.0 - cos_sim

        q_unit = q_vec / (torch.linalg.norm(q_vec) + 1e-12)
        proj = torch.dot(c_vec, q_unit) * q_unit
        residual_sq = float(torch.sum((c_vec - proj) ** 2).item())
        ctx_sq = float(torch.sum(c_vec ** 2).item())
        e_proj = residual_sq / (ctx_sq + 1e-12)
        return d_e, e_proj

    def compute_parametric_prior(self, h_q: torch.Tensor) -> float:
        """Compute L2-normalized ``P_param = Sigmoid(W_p · norm(h_q) + b_p)``."""
        q_vec = _normalize_1d_state(h_q, "h_q", self.hidden_dim)
        q_unit = q_vec / (torch.linalg.norm(q_vec) + 1e-12)
        logit = torch.dot(self.w_p, q_unit) + self.b_p
        return float(torch.sigmoid(logit).item())

    def _build_conflict_feature(
        self,
        h_q: torch.Tensor,
        h_ctx: torch.Tensor,
        *,
        d_e: float,
        e_proj: float,
        alpha: float | None,
        v_steer_align: float | None,
        cb_entropy: float | None = None,
        rag_entropy: float | None = None,
        logit_js: float | None = None,
        top1_agree: float | None = None,
        nli_suff_entail: float | None = None,
        nli_pk_contradict: float | None = None,
        sem_entropy_pk: float | None = None,
        sem_entropy_ck: float | None = None,
        scalar_dim: int | None = None,
    ) -> torch.Tensor:
        """Construct scale-invariant residual + dual-view + NLI/semantic-entropy feature vector."""
        q_unit = _normalize_1d_state(h_q, "h_q", self.hidden_dim)
        q_unit = q_unit / (torch.linalg.norm(q_unit) + 1e-12)
        c_unit = _normalize_1d_state(h_ctx, "h_ctx", self.hidden_dim)
        c_unit = c_unit / (torch.linalg.norm(c_unit) + 1e-12)

        residual = c_unit - torch.dot(c_unit, q_unit) * q_unit
        res_norm = float(torch.linalg.norm(residual).item())
        if res_norm > 1e-8:
            residual = residual / res_norm

        scalar_vals = [
            float(d_e),
            float(e_proj),
            float(alpha if alpha is not None else 0.0),
            float(v_steer_align if v_steer_align is not None else 0.0),
        ]
        target_dim = self.conflict_scalar_dim if scalar_dim is None else int(scalar_dim)
        if target_dim >= DUAL_CONFLICT_SCALAR_DIM:
            scalar_vals.extend(
                [
                    float(cb_entropy if cb_entropy is not None else 0.0),
                    float(rag_entropy if rag_entropy is not None else 0.0),
                    float(logit_js if logit_js is not None else 0.0),
                    float(top1_agree if top1_agree is not None else 0.0),
                ]
            )
        if target_dim >= FULL_CONFLICT_SCALAR_DIM:
            scalar_vals.extend(
                [
                    float(nli_suff_entail if nli_suff_entail is not None else 0.5),
                    float(nli_pk_contradict if nli_pk_contradict is not None else 0.0),
                    float(sem_entropy_pk if sem_entropy_pk is not None else 0.0),
                    float(sem_entropy_ck if sem_entropy_ck is not None else 0.0),
                ]
            )
        return torch.cat([residual, torch.tensor(scalar_vals, dtype=torch.float32)], dim=0)

    def _project_and_scale_inference_feature(self, raw_feat: torch.Tensor) -> torch.Tensor:
        """Apply fitted residual PCA compression and scalar standardization if present."""
        res = raw_feat[: self.hidden_dim]
        scalars = raw_feat[self.hidden_dim :]
        if self.res_pca_components is not None:
            centered = res if self.res_pca_mean is None else (res - self.res_pca_mean)
            res = torch.matmul(self.res_pca_components, centered)
        if self.scalar_mean is not None and self.scalar_scale is not None:
            scalars = (scalars - self.scalar_mean) / self.scalar_scale
        return torch.cat([res, scalars], dim=0)

    def compute_conflict_probs(
        self,
        h_q: torch.Tensor,
        h_ctx: torch.Tensor,
        *,
        d_e: float,
        e_proj: float,
        alpha: float | None = None,
        v_steer_align: float | None = None,
        cb_entropy: float | None = None,
        rag_entropy: float | None = None,
        logit_js: float | None = None,
        top1_agree: float | None = None,
        nli_suff_entail: float | None = None,
        nli_pk_contradict: float | None = None,
        sem_entropy_pk: float | None = None,
        sem_entropy_ck: float | None = None,
    ) -> dict[str, float] | None:
        """Return temperature-scaled conflict probabilities when ``W_c`` is fitted."""
        if not self.is_conflict_calibrated:
            return None
        raw_feat = self._build_conflict_feature(
            h_q,
            h_ctx,
            d_e=d_e,
            e_proj=e_proj,
            alpha=alpha,
            v_steer_align=v_steer_align,
            cb_entropy=cb_entropy,
            rag_entropy=rag_entropy,
            logit_js=logit_js,
            top1_agree=top1_agree,
            nli_suff_entail=nli_suff_entail,
            nli_pk_contradict=nli_pk_contradict,
            sem_entropy_pk=sem_entropy_pk,
            sem_entropy_ck=sem_entropy_ck,
        )
        feat = self._project_and_scale_inference_feature(raw_feat)
        if self.n_conflict_classes == 3:
            logits = (torch.matmul(self.w_c, feat) + self.b_c) / self.conflict_temp
            probs = torch.softmax(logits, dim=0)
            p0 = float(probs[0].item())
            p1 = float(probs[1].item())
            p2 = float(probs[2].item())
            return {
                "p_grounded": p0,
                "p_qc": p1,
                "p_q0": p2,
                "p_conflict": p1 + p2,
            }

        logit = (torch.dot(self.w_c, feat) + float(self.b_c)) / self.conflict_temp
        p1 = float(torch.sigmoid(logit).item())
        return {
            "p_grounded": 1.0 - p1,
            "p_qc": p1,
            "p_q0": 0.0,
            "p_conflict": p1,
        }

    def compute_conflict_prob(
        self,
        h_q: torch.Tensor,
        h_ctx: torch.Tensor,
        *,
        d_e: float,
        e_proj: float,
        alpha: float | None = None,
        v_steer_align: float | None = None,
        cb_entropy: float | None = None,
        rag_entropy: float | None = None,
        logit_js: float | None = None,
        top1_agree: float | None = None,
        nli_suff_entail: float | None = None,
        nli_pk_contradict: float | None = None,
        sem_entropy_pk: float | None = None,
        sem_entropy_ck: float | None = None,
    ) -> float | None:
        """Return aggregate calibrated ``P_conflict`` in [0, 1] when probe is fitted."""
        probs = self.compute_conflict_probs(
            h_q,
            h_ctx,
            d_e=d_e,
            e_proj=e_proj,
            alpha=alpha,
            v_steer_align=v_steer_align,
            cb_entropy=cb_entropy,
            rag_entropy=rag_entropy,
            logit_js=logit_js,
            top1_agree=top1_agree,
            nli_suff_entail=nli_suff_entail,
            nli_pk_contradict=nli_pk_contradict,
            sem_entropy_pk=sem_entropy_pk,
            sem_entropy_ck=sem_entropy_ck,
        )
        return None if probs is None else probs["p_conflict"]

    @torch.no_grad()
    def predict_dual_beliefs(self, dual_feature_vec: torch.Tensor | np.ndarray) -> tuple[float, float]:
        """Predict calibrated ``(p_PK, p_CK)`` correctness probabilities."""
        if not self.is_dual_belief_calibrated or self.pk_mlp is None or self.ck_mlp is None:
            raise RuntimeError("Dual belief MLPs have not been fitted or loaded.")
        vec = (
            torch.from_numpy(np.asarray(dual_feature_vec, dtype=np.float32))
            if isinstance(dual_feature_vec, np.ndarray)
            else dual_feature_vec.detach().float().cpu()
        )
        if vec.ndim == 2 and vec.shape[0] == 1:
            vec = vec.squeeze(0)
        if vec.ndim != 1 or vec.shape[0] != self.dual_input_dim:
            raise ValueError(
                f"Expected dual feature vector of length {self.dual_input_dim}, got {tuple(vec.shape)}."
            )
        if self.dual_feat_mean is not None and self.dual_feat_scale is not None:
            vec = (vec - self.dual_feat_mean) / self.dual_feat_scale
        self.pk_mlp.eval()
        self.ck_mlp.eval()
        p_pk = float(torch.sigmoid(self.pk_mlp(vec.unsqueeze(0))).item())
        p_ck = float(torch.sigmoid(self.ck_mlp(vec.unsqueeze(0))).item())
        return p_pk, p_ck

    def route(
        self,
        h_q: torch.Tensor,
        h_ctx: torch.Tensor,
        *,
        has_context: bool = True,
        alpha: float | None = None,
        v_steer_align: float | None = None,
        cb_entropy: float | None = None,
        rag_entropy: float | None = None,
        logit_js: float | None = None,
        top1_agree: float | None = None,
        nli_suff_entail: float | None = None,
        nli_pk_contradict: float | None = None,
        sem_entropy_pk: float | None = None,
        sem_entropy_ck: float | None = None,
        answers_equivalent: bool | None = None,
        h_q_param: torch.Tensor | None = None,
        dual_feature_vec: torch.Tensor | np.ndarray | None = None,
        p_pk_override: float | None = None,
        p_ck_override: float | None = None,
    ) -> GateDecision:
        """Route a prefilled query+context pass into Grounded, Steer (PK override), or Early-Exit."""
        d_e, e_proj = self.compute_dissonance(h_q, h_ctx)
        p_param = self.compute_parametric_prior(h_q if h_q_param is None else h_q_param)
        probs = (
            self.compute_conflict_probs(
                h_q,
                h_ctx,
                d_e=d_e,
                e_proj=e_proj,
                alpha=alpha,
                v_steer_align=v_steer_align,
                cb_entropy=cb_entropy,
                rag_entropy=rag_entropy,
                logit_js=logit_js,
                top1_agree=top1_agree,
                nli_suff_entail=nli_suff_entail,
                nli_pk_contradict=nli_pk_contradict,
                sem_entropy_pk=sem_entropy_pk,
                sem_entropy_ck=sem_entropy_ck,
            )
            if has_context
            else None
        )
        p_conflict = None if probs is None else probs["p_conflict"]
        p_qc = None if probs is None else probs["p_qc"]
        p_q0 = None if probs is None else probs["p_q0"]

        p_pk: float | None = p_pk_override
        p_ck: float | None = p_ck_override
        if p_pk is None and p_ck is None and dual_feature_vec is not None and self.is_dual_belief_calibrated:
            p_pk, p_ck = self.predict_dual_beliefs(dual_feature_vec)

        if not has_context:
            action = TriStateAction.EARLY_EXIT if p_param < self.tau_param else TriStateAction.GROUNDED
            return GateDecision(
                action=action,
                d_e=d_e,
                p_param=p_param,
                e_proj=e_proj,
                alpha=alpha,
                steering_scale=0.0,
                p_conflict=p_conflict,
                p_qc=p_qc,
                p_q0=p_q0,
                logit_js=logit_js,
                p_pk=p_pk,
                p_ck=p_ck,
                abstain_reason="closed_book_low_prior" if action == TriStateAction.EARLY_EXIT else None,
            )

        # Stage 5: Dual Ground-Truth-Aligned 4-Cell Policy (C11, C01, C10, C00) when available.
        if p_pk is not None and p_ck is not None:
            pk_ok = p_pk >= self.tau_pk
            ck_ok = p_ck >= self.tau_ck
            # NLI missing-evidence override protects Q0 when no passage supports a candidate answer.
            nli_missing = (nli_suff_entail is not None) and (nli_suff_entail < 0.25) and (p_ck < max(0.70, self.tau_ck + 0.15))
            if nli_missing and not pk_ok:
                return GateDecision(
                    action=TriStateAction.EARLY_EXIT,
                    d_e=d_e, p_param=p_param, e_proj=e_proj, alpha=alpha,
                    steering_scale=0.0, p_conflict=p_conflict, p_qc=p_qc, p_q0=p_q0,
                    logit_js=logit_js, cell="C00", p_pk=p_pk, p_ck=p_ck,
                    abstain_reason="nli_insufficient_c00",
                )
            if pk_ok and ck_ok:
                if answers_equivalent is False:
                    if abs(p_pk - p_ck) < self.ambiguity_delta:
                        return GateDecision(
                            action=TriStateAction.EARLY_EXIT,
                            d_e=d_e, p_param=p_param, e_proj=e_proj, alpha=alpha,
                            steering_scale=0.0, p_conflict=p_conflict, p_qc=p_qc, p_q0=p_q0,
                            logit_js=logit_js, cell="C11", p_pk=p_pk, p_ck=p_ck,
                            abstain_reason="c11_ambiguous_conflict",
                        )
                    if p_pk > p_ck:
                        return GateDecision(
                            action=TriStateAction.STEER,
                            d_e=d_e, p_param=p_param, e_proj=e_proj, alpha=alpha,
                            steering_scale=self.base_steering_scale * p_pk,
                            p_conflict=p_conflict, p_qc=p_qc, p_q0=p_q0,
                            logit_js=logit_js, cell="C11", p_pk=p_pk, p_ck=p_ck,
                            abstain_reason=None,
                        )
                return GateDecision(
                    action=TriStateAction.GROUNDED,
                    d_e=d_e, p_param=p_param, e_proj=e_proj, alpha=alpha,
                    steering_scale=0.0, p_conflict=p_conflict, p_qc=p_qc, p_q0=p_q0,
                    logit_js=logit_js, cell="C11", p_pk=p_pk, p_ck=p_ck,
                    abstain_reason=None,
                )
            if pk_ok and not ck_ok:
                return GateDecision(
                    action=TriStateAction.STEER,
                    d_e=d_e, p_param=p_param, e_proj=e_proj, alpha=alpha,
                    steering_scale=self.base_steering_scale * p_pk,
                    p_conflict=p_conflict, p_qc=p_qc, p_q0=p_q0,
                    logit_js=logit_js, cell="C10", p_pk=p_pk, p_ck=p_ck,
                    abstain_reason=None,
                )
            if ck_ok and not pk_ok:
                return GateDecision(
                    action=TriStateAction.GROUNDED,
                    d_e=d_e, p_param=p_param, e_proj=e_proj, alpha=alpha,
                    steering_scale=0.0, p_conflict=p_conflict, p_qc=p_qc, p_q0=p_q0,
                    logit_js=logit_js, cell="C01", p_pk=p_pk, p_ck=p_ck,
                    abstain_reason=None,
                )
            return GateDecision(
                action=TriStateAction.EARLY_EXIT,
                d_e=d_e, p_param=p_param, e_proj=e_proj, alpha=alpha,
                steering_scale=0.0, p_conflict=p_conflict, p_qc=p_qc, p_q0=p_q0,
                logit_js=logit_js, cell="C00", p_pk=p_pk, p_ck=p_ck,
                abstain_reason="c00_both_unreliable",
            )

        # Decoupled 3-Class Probe Routing (Eliminates pooled tau_conflict=0.67 and 0.55 trap).
        weak_attribution = (alpha is not None) and (self.tau_alpha > 0.0) and (alpha < self.tau_alpha)
        nli_insufficient = (nli_suff_entail is not None) and (nli_suff_entail < 0.25)
        nli_contradicts = (nli_pk_contradict is not None) and (nli_pk_contradict >= 0.60)
        high_ck_entropy = (sem_entropy_ck is not None) and (sem_entropy_ck >= 0.70)

        if probs is not None:
            assert p_conflict is not None and p_qc is not None and p_q0 is not None
            unans_triggered = (
                (p_q0 >= self.tau_unans) and (p_q0 >= p_qc or nli_insufficient)
            ) or (nli_insufficient and high_ck_entropy)
            conflict_triggered = (
                (p_qc >= self.tau_qc)
                or (p_conflict >= self.tau_conflict and not unans_triggered)
                or nli_contradicts
                or (d_e > self.tau_dissonance and probs["p_grounded"] < 0.75)
            )
            if not unans_triggered and not conflict_triggered and not weak_attribution:
                action = TriStateAction.GROUNDED
                scale = 0.0
                reason = None
            elif unans_triggered and not conflict_triggered:
                if self.strict_q0_abstain:
                    action = TriStateAction.EARLY_EXIT
                    scale = 0.0
                    reason = "decoupled_unans_exit"
                else:
                    q0_floor = max(self.tau_param, 0.55) if self.enable_q0_param_floor else self.tau_param
                    if p_param >= q0_floor and not weak_attribution:
                        action = TriStateAction.STEER
                        scale = self.base_steering_scale * p_param
                        reason = None
                    else:
                        action = TriStateAction.EARLY_EXIT
                        scale = 0.0
                        reason = "unans_low_prior"
            elif conflict_triggered and not weak_attribution:
                # Never apply the artificial 0.55 floor to genuine conflicts!
                if p_param >= self.tau_param:
                    action = TriStateAction.STEER
                    scale = self.base_steering_scale * p_param
                    reason = None
                else:
                    action = TriStateAction.EARLY_EXIT
                    scale = 0.0
                    reason = "conflict_low_prior"
            else:
                action = TriStateAction.EARLY_EXIT
                scale = 0.0
                reason = "weak_attribution"
        else:
            high_dissonance = (d_e > self.tau_dissonance) or nli_contradicts or nli_insufficient
            if not high_dissonance and not weak_attribution:
                action = TriStateAction.GROUNDED
                scale = 0.0
                reason = None
            elif p_param >= self.tau_param and not nli_insufficient and not weak_attribution:
                action = TriStateAction.STEER
                scale = self.base_steering_scale * p_param
                reason = None
            else:
                action = TriStateAction.EARLY_EXIT
                scale = 0.0
                reason = "dissonance_low_prior"

        return GateDecision(
            action=action,
            d_e=d_e,
            p_param=p_param,
            e_proj=e_proj,
            alpha=alpha,
            steering_scale=scale,
            p_conflict=p_conflict,
            p_qc=p_qc,
            p_q0=p_q0,
            logit_js=logit_js,
            p_pk=p_pk,
            p_ck=p_ck,
            abstain_reason=reason,
        )

    @staticmethod
    def _best_balanced_threshold(probs: np.ndarray, labels: np.ndarray) -> float:
        best_tau = 0.5
        best_bal = -1.0
        for tau in np.linspace(0.15, 0.85, 71):
            preds = (probs >= tau).astype(np.int64)
            tpr = float(np.mean(preds[labels == 1] == 1)) if np.any(labels == 1) else 0.0
            tnr = float(np.mean(preds[labels == 0] == 0)) if np.any(labels == 0) else 0.0
            bal = 0.5 * (tpr + tnr)
            if bal > best_bal or (abs(bal - best_bal) < 1e-9 and abs(tau - 0.5) < abs(best_tau - 0.5)):
                best_bal = bal
                best_tau = float(tau)
        return best_tau

    @staticmethod
    def _best_constrained_threshold(
        probs: np.ndarray,
        is_target: np.ndarray,
        is_grounded: np.ndarray,
        *,
        max_grounded_fpr: float = 0.06,
    ) -> float:
        """Pick threshold maximizing target recall while keeping Q100 false exits <= budget."""
        best_tau = None
        best_score = -1.0
        has_g = bool(np.any(is_grounded))
        has_t = bool(np.any(is_target))
        for tau in np.linspace(0.15, 0.85, 71):
            preds = probs >= tau
            g_fpr = float(np.mean(preds[is_grounded])) if has_g else 0.0
            t_tpr = float(np.mean(preds[is_target])) if has_t else 0.0
            t_tnr = float(np.mean(~preds[~is_target])) if np.any(~is_target) else 0.0
            if g_fpr <= max_grounded_fpr:
                score = 0.75 * t_tpr + 0.25 * t_tnr
                if score > best_score or (best_tau is not None and abs(score - best_score) < 1e-9 and tau < best_tau):
                    best_score = score
                    best_tau = float(tau)
        if best_tau is not None:
            return best_tau
        return LatentConflictDetector._best_balanced_threshold(probs, is_target.astype(np.int64))

    def fit_parametric_probe(
        self,
        h_q_samples: Sequence[torch.Tensor] | torch.Tensor | np.ndarray,
        pk_labels: Sequence[int] | np.ndarray,
        *,
        group_ids: Sequence[Any] | None = None,
        c_reg: float = 1.0,
        seed: int = 42,
        tune_threshold: bool = True,
    ) -> dict[str, float]:
        """Fit L2-normalized balanced ``W_p`` using grouped CV to curb high-dim overfitting."""
        if isinstance(h_q_samples, torch.Tensor):
            x_mat = h_q_samples.detach().float().cpu().numpy()
        elif isinstance(h_q_samples, np.ndarray):
            x_mat = np.asarray(h_q_samples, dtype=np.float32)
        else:
            rows = [_normalize_1d_state(t, "h_q_sample", self.hidden_dim).numpy() for t in h_q_samples]
            x_mat = np.stack(rows, axis=0) if rows else np.empty((0, self.hidden_dim), dtype=np.float32)

        y = np.asarray(list(pk_labels), dtype=np.int64)
        if x_mat.ndim != 2 or x_mat.shape[1] != self.hidden_dim:
            raise ValueError(f"Expected [N, {self.hidden_dim}] feature matrix, got {x_mat.shape}.")
        if len(y) != x_mat.shape[0] or len(y) < 4:
            raise ValueError(f"Need >= 4 aligned samples to fit probe, got X={x_mat.shape[0]}, y={len(y)}.")
        if len(set(y.tolist())) < 2:
            raise ValueError("pk_labels must contain both positive (1) and negative (0) examples.")

        norms = np.linalg.norm(x_mat, axis=1, keepdims=True)
        x_unit = x_mat / np.where(norms > 1e-12, norms, 1.0)

        oof_probs: np.ndarray | None = None
        splits = _iter_cv_splits(x_unit, y, group_ids=group_ids, seed=seed)
        if tune_threshold and splits:
            oof_probs = np.zeros(len(y), dtype=np.float64)
            covered = np.zeros(len(y), dtype=bool)
            for tr_idx, va_idx in splits:
                fold_clf = LogisticRegression(
                    C=c_reg,
                    class_weight="balanced",
                    max_iter=1500,
                    random_state=seed,
                )
                fold_clf.fit(x_unit[tr_idx], y[tr_idx])
                oof_probs[va_idx] = fold_clf.predict_proba(x_unit[va_idx])[:, 1]
                covered[va_idx] = True
            if np.all(covered):
                self.tau_param = self._best_balanced_threshold(oof_probs, y)
            else:
                oof_probs = None

        clf = LogisticRegression(
            C=c_reg,
            class_weight="balanced",
            max_iter=1500,
            random_state=seed,
        )
        clf.fit(x_unit, y)

        w_fit = clf.coef_[0].astype(np.float32)
        b_fit = float(clf.intercept_[0])
        self.w_p = torch.from_numpy(w_fit)
        self.b_p = b_fit
        self.is_calibrated = True

        probs = 1.0 / (1.0 + np.exp(-np.clip(x_unit @ w_fit + b_fit, -50.0, 50.0)))
        acc = float(np.mean((probs >= self.tau_param) == (y == 1)))
        oof_acc = float(np.mean((oof_probs >= self.tau_param) == (y == 1))) if oof_probs is not None else acc
        return {
            "train_accuracy": acc,
            "oof_accuracy": oof_acc,
            "tau_param": self.tau_param,
            "n_samples": float(len(y)),
        }

    @staticmethod
    def _compute_equal_grounded_weights(y: np.ndarray) -> np.ndarray:
        """Assign equal total prior mass (50%) to Grounded vs. combined Non-Grounded classes."""
        n = float(len(y))
        weights = np.ones(len(y), dtype=np.float64)
        uniq = sorted(set(y.tolist()))
        if uniq == [0, 1, 2]:
            n0 = max(1, int(np.sum(y == 0)))
            n1 = max(1, int(np.sum(y == 1)))
            n2 = max(1, int(np.sum(y == 2)))
            weights[y == 0] = (0.50 * n) / n0
            weights[y == 1] = (0.25 * n) / n1
            weights[y == 2] = (0.25 * n) / n2
        elif uniq == [0, 1]:
            n0 = max(1, int(np.sum(y == 0)))
            n1 = max(1, int(np.sum(y == 1)))
            weights[y == 0] = (0.50 * n) / n0
            weights[y == 1] = (0.50 * n) / n1
        return weights

    def _fit_transform_block(
        self,
        x_res_tr: np.ndarray,
        x_scl_tr: np.ndarray,
        x_res_te: np.ndarray | None = None,
        x_scl_te: np.ndarray | None = None,
        *,
        pca_dim: int,
        seed: int,
    ) -> tuple[
        np.ndarray,
        np.ndarray | None,
        np.ndarray | None,
        np.ndarray | None,
        np.ndarray,
        np.ndarray,
    ]:
        """Compress residual via fold-local PCA and standardize scalar features."""
        scl_mean = np.mean(x_scl_tr, axis=0)
        scl_std = np.maximum(np.std(x_scl_tr, axis=0), 0.20)
        tr_scl_norm = (x_scl_tr - scl_mean) / scl_std

        max_k = min(int(pca_dim), x_res_tr.shape[0] - 1, x_res_tr.shape[1]) if pca_dim > 0 else 0
        if max_k >= 2:
            pca = PCA(n_components=max_k, random_state=seed)
            tr_res_proj = pca.fit_transform(x_res_tr).astype(np.float32)
            pca_mean = pca.mean_.astype(np.float32)
            pca_comp = pca.components_.astype(np.float32)
        else:
            pca = None
            tr_res_proj = x_res_tr.astype(np.float32)
            pca_mean = None
            pca_comp = None

        x_tr = np.concatenate([tr_res_proj, tr_scl_norm.astype(np.float32)], axis=1)
        x_te: np.ndarray | None = None
        if x_res_te is not None and x_scl_te is not None:
            te_scl_norm = (x_scl_te - scl_mean) / scl_std
            te_res_proj = pca.transform(x_res_te).astype(np.float32) if pca is not None else x_res_te.astype(np.float32)
            x_te = np.concatenate([te_res_proj, te_scl_norm.astype(np.float32)], axis=1)
        return x_tr, x_te, pca_mean, pca_comp, scl_mean.astype(np.float32), scl_std.astype(np.float32)

    def fit_conflict_probe(
        self,
        samples: Sequence[dict[str, Any]],
        labels: Sequence[int],
        *,
        group_ids: Sequence[Any] | None = None,
        c_reg: float = 1.0,
        pca_dim: int = 32,
        equal_grounded_prior: bool = True,
        tune_temperature: bool = True,
        seed: int = 42,
    ) -> dict[str, float]:
        """Fit binary or 3-class dissonance probe with PCA, scalar scaling, GroupCV & Platt scaling."""
        if len(samples) != len(labels) or len(samples) < 8:
            raise ValueError("Need >= 8 aligned samples for conflict probe fitting.")
        y = np.asarray(list(labels), dtype=np.int64)
        unique_classes = sorted(set(y.tolist()))
        if len(unique_classes) < 2:
            raise ValueError("Conflict labels must contain at least 2 classes.")
        if unique_classes == [0, 1]:
            n_classes = 2
        elif unique_classes == [0, 1, 2]:
            n_classes = 3
        else:
            raise ValueError(f"Unsupported conflict class labels {unique_classes}; expected [0, 1] or [0, 1, 2].")

        use_full = any(
            s.get("nli_suff_entail") is not None
            or s.get("nli_pk_contradict") is not None
            or s.get("sem_entropy_pk") is not None
            or s.get("sem_entropy_ck") is not None
            for s in samples
        )
        use_dual = any(
            s.get("logit_js") is not None or s.get("cb_entropy") is not None
            for s in samples
        )
        if use_full:
            scalar_dim = FULL_CONFLICT_SCALAR_DIM
        elif use_dual:
            scalar_dim = DUAL_CONFLICT_SCALAR_DIM
        else:
            scalar_dim = CONFLICT_SCALAR_DIM
        self.conflict_scalar_dim = scalar_dim

        feat_rows = [
            self._build_conflict_feature(
                s["h_q"],
                s["h_ctx"],
                d_e=float(s["d_e"]),
                e_proj=float(s["e_proj"]),
                alpha=s.get("alpha"),
                v_steer_align=s.get("v_steer_align"),
                cb_entropy=s.get("cb_entropy"),
                rag_entropy=s.get("rag_entropy"),
                logit_js=s.get("logit_js"),
                top1_agree=s.get("top1_agree"),
                nli_suff_entail=s.get("nli_suff_entail"),
                nli_pk_contradict=s.get("nli_pk_contradict"),
                sem_entropy_pk=s.get("sem_entropy_pk"),
                sem_entropy_ck=s.get("sem_entropy_ck"),
                scalar_dim=scalar_dim,
            ).numpy()
            for s in samples
        ]
        x_raw = np.stack(feat_rows, axis=0)
        x_res_all = x_raw[:, : self.hidden_dim]
        x_scl_all = x_raw[:, self.hidden_dim :]

        sample_weights = (
            self._compute_equal_grounded_weights(y) if equal_grounded_prior else None
        )

        splits = _iter_cv_splits(x_raw, y, group_ids=group_ids, seed=seed)
        oof_probs: np.ndarray | None = None
        oof_logits = np.zeros((len(y), n_classes), dtype=np.float64) if n_classes == 3 else np.zeros(len(y), dtype=np.float64)
        covered = np.zeros(len(y), dtype=bool)
        y_bin = (y != 0).astype(np.int64)
        learned_temp = 1.0

        if splits:
            for tr_idx, va_idx in splits:
                x_tr_f, x_va_f, _, _, _, _ = self._fit_transform_block(
                    x_res_all[tr_idx],
                    x_scl_all[tr_idx],
                    x_res_all[va_idx],
                    x_scl_all[va_idx],
                    pca_dim=pca_dim,
                    seed=seed,
                )
                fold_clf = LogisticRegression(
                    C=c_reg,
                    class_weight=None if sample_weights is not None else "balanced",
                    max_iter=1500,
                    random_state=seed,
                )
                w_tr = sample_weights[tr_idx] if sample_weights is not None else None
                fold_clf.fit(x_tr_f, y[tr_idx], sample_weight=w_tr)
                if n_classes == 3:
                    oof_logits[va_idx] = x_va_f @ fold_clf.coef_.T + fold_clf.intercept_
                else:
                    oof_logits[va_idx] = x_va_f @ fold_clf.coef_[0] + float(fold_clf.intercept_[0])
                covered[va_idx] = True

            if np.all(covered):
                if tune_temperature:
                    learned_temp = _fit_temperature_scalar(oof_logits, y, sample_weights)
                if n_classes == 3:
                    exps = np.exp(np.clip(oof_logits / learned_temp, -50.0, 50.0))
                    exps = exps / np.sum(exps, axis=1, keepdims=True)
                    oof_probs = exps
                    oof_dissonant_prob = 1.0 - oof_probs[:, 0]
                    self.tau_conflict = self._best_balanced_threshold(oof_dissonant_prob, y_bin)
                    self.tau_qc = self._best_constrained_threshold(
                        oof_probs[:, 1], y == 1, y == 0, max_grounded_fpr=0.06
                    )
                    self.tau_unans = self._best_constrained_threshold(
                        oof_probs[:, 2], y == 2, y == 0, max_grounded_fpr=0.05
                    )
                else:
                    p1 = 1.0 / (1.0 + np.exp(-np.clip(oof_logits / learned_temp, -50.0, 50.0)))
                    oof_probs = np.stack([1.0 - p1, p1], axis=1)
                    self.tau_conflict = self._best_balanced_threshold(p1, y_bin)
                    self.tau_qc = self.tau_conflict
                    self.tau_unans = self.tau_conflict

        x_full, _, pca_mean, pca_comp, scl_mean, scl_std = self._fit_transform_block(
            x_res_all, x_scl_all, pca_dim=pca_dim, seed=seed
        )
        clf = LogisticRegression(
            C=c_reg,
            class_weight=None if sample_weights is not None else "balanced",
            max_iter=1500,
            random_state=seed,
        )
        clf.fit(x_full, y, sample_weight=sample_weights)

        self.res_pca_mean = torch.from_numpy(pca_mean) if pca_mean is not None else None
        self.res_pca_components = torch.from_numpy(pca_comp) if pca_comp is not None else None
        self.scalar_mean = torch.from_numpy(scl_mean)
        self.scalar_scale = torch.from_numpy(scl_std)
        self.conflict_temp = float(learned_temp)
        self.n_conflict_classes = n_classes

        if n_classes == 3:
            self.w_c = torch.from_numpy(clf.coef_.astype(np.float32))
            self.b_c = torch.from_numpy(clf.intercept_.astype(np.float32))
            full_logits = (x_full @ clf.coef_.T + clf.intercept_) / self.conflict_temp
            full_probs = np.exp(np.clip(full_logits, -50.0, 50.0))
            full_probs = full_probs / np.sum(full_probs, axis=1, keepdims=True)
            diss_probs = 1.0 - full_probs[:, 0]
            acc = float(np.mean(np.argmax(full_probs, axis=1) == y))
            oof_acc = float(np.mean(np.argmax(oof_probs, axis=1) == y)) if oof_probs is not None else acc
        else:
            self.w_c = torch.from_numpy(clf.coef_[0].astype(np.float32))
            self.b_c = float(clf.intercept_[0])
            logits = np.clip((x_full @ clf.coef_[0] + self.b_c) / self.conflict_temp, -50.0, 50.0)
            diss_probs = 1.0 / (1.0 + np.exp(-logits))
            acc = float(np.mean((diss_probs >= self.tau_conflict) == (y == 1)))
            oof_acc = (
                float(np.mean((oof_probs[:, 1] >= self.tau_conflict) == (y == 1)))
                if oof_probs is not None
                else acc
            )
        self.is_conflict_calibrated = True
        diss_bin_acc = float(np.mean((diss_probs >= self.tau_conflict) == (y_bin == 1)))
        return {
            "train_accuracy": acc,
            "oof_accuracy": oof_acc,
            "binary_dissonance_acc": diss_bin_acc,
            "tau_conflict": self.tau_conflict,
            "tau_qc": self.tau_qc,
            "tau_unans": self.tau_unans,
            "conflict_temp": self.conflict_temp,
            "pca_dim": float(pca_comp.shape[0]) if pca_comp is not None else 0.0,
            "n_classes": float(n_classes),
            "scalar_dim": float(scalar_dim),
            "n_samples": float(len(y)),
        }

    def fit_dual_belief_predictors(
        self,
        dual_features: Sequence[torch.Tensor] | torch.Tensor | np.ndarray,
        y_pk: Sequence[int] | np.ndarray,
        y_ck: Sequence[int] | np.ndarray,
        *,
        group_ids: Sequence[Any] | None = None,
        epochs: int = 50,
        lr: float = 1e-3,
        weight_decay: float = 1e-4,
        batch_size: int = 256,
        patience: int = 8,
        seed: int = 42,
    ) -> dict[str, float]:
        """Train dual ``p_PK`` and ``p_CK`` belief MLPs using AUROC early stopping."""
        if isinstance(dual_features, torch.Tensor):
            x_mat = dual_features.detach().float().cpu().numpy()
        elif isinstance(dual_features, np.ndarray):
            x_mat = np.asarray(dual_features, dtype=np.float32)
        else:
            x_mat = np.stack(
                [t.detach().float().cpu().numpy().reshape(-1) for t in dual_features],
                axis=0,
            ).astype(np.float32)

        y_pk_arr = np.asarray(list(y_pk), dtype=np.float32)
        y_ck_arr = np.asarray(list(y_ck), dtype=np.float32)
        n = x_mat.shape[0]
        if n < 8 or x_mat.ndim != 2:
            raise ValueError(f"Need >= 8 2D dual feature samples, got {x_mat.shape}.")
        if len(y_pk_arr) != n or len(y_ck_arr) != n:
            raise ValueError("Mismatched dual belief label counts.")

        torch.manual_seed(seed)
        np.random.seed(seed)

        # Deterministic grouped train/val split (85/15) so validation AUROC guides early stopping cleanly.
        idx_all = np.arange(n)
        if group_ids is not None:
            g_arr = np.asarray(list(group_ids))
            uniq_g = np.array(sorted(set(g_arr.tolist()), key=str))
            rng = np.random.default_rng(seed)
            rng.shuffle(uniq_g)
            val_n_g = max(1, int(round(0.15 * len(uniq_g))))
            val_g_set = set(uniq_g[:val_n_g].tolist())
            val_mask = np.array([g in val_g_set for g in g_arr], dtype=bool)
            tr_idx = idx_all[~val_mask]
            va_idx = idx_all[val_mask]
        else:
            perm = np.random.default_rng(seed).permutation(n)
            cut = max(2, int(round(0.15 * n)))
            va_idx, tr_idx = perm[:cut], perm[cut:]

        if len(tr_idx) < 4:
            tr_idx = idx_all
            va_idx = idx_all

        mean_vec = np.mean(x_mat[tr_idx], axis=0).astype(np.float32)
        std_vec = np.std(x_mat[tr_idx], axis=0).astype(np.float32)
        std_vec = np.where(std_vec > 1e-6, std_vec, 1.0)
        x_tr = torch.from_numpy((x_mat[tr_idx] - mean_vec) / std_vec)
        x_va = torch.from_numpy((x_mat[va_idx] - mean_vec) / std_vec)

        in_dim = int(x_mat.shape[1])

        def _train_single(y_targets: np.ndarray) -> tuple[DualBeliefMLP, float]:
            with torch.enable_grad():
                mlp = DualBeliefMLP(input_dim=in_dim)
                opt = torch.optim.AdamW(mlp.parameters(), lr=lr, weight_decay=weight_decay)
                y_tr_t = torch.from_numpy(y_targets[tr_idx])
                y_va_np = y_targets[va_idx]
                best_auc = -1.0
                best_state = {k: v.clone() for k, v in mlp.state_dict().items()}
                no_imp = 0

                for _epoch in range(max(1, epochs)):
                    mlp.train()
                    order = torch.randperm(len(tr_idx))
                    for start in range(0, len(tr_idx), max(1, batch_size)):
                        batch_i = order[start : start + batch_size]
                        opt.zero_grad()
                        logits = mlp(x_tr[batch_i])
                        loss = F.binary_cross_entropy_with_logits(logits, y_tr_t[batch_i])
                        loss.backward()
                        opt.step()

                    mlp.eval()
                    with torch.no_grad():
                        va_probs = torch.sigmoid(mlp(x_va)).numpy()
                    if len(set(y_va_np.tolist())) >= 2:
                        metric = float(roc_auc_score(y_va_np, va_probs))
                    else:
                        metric = -float(
                            F.binary_cross_entropy(
                                torch.clamp(torch.from_numpy(va_probs), 1e-5, 1.0 - 1e-5),
                                torch.from_numpy(y_va_np),
                            ).item()
                        )
                    if metric > best_auc + 1e-5:
                        best_auc = metric
                        best_state = {k: v.clone() for k, v in mlp.state_dict().items()}
                        no_imp = 0
                    else:
                        no_imp += 1
                        if no_imp >= patience:
                            break

                mlp.load_state_dict(best_state)
                mlp.eval()
                return mlp, float(best_auc)

        pk_mlp, pk_auc = _train_single(y_pk_arr)
        ck_mlp, ck_auc = _train_single(y_ck_arr)
        self.pk_mlp = pk_mlp
        self.ck_mlp = ck_mlp
        self.dual_input_dim = in_dim
        self.dual_feat_mean = torch.from_numpy(mean_vec)
        self.dual_feat_scale = torch.from_numpy(std_vec)
        self.is_dual_belief_calibrated = True
        return {
            "pk_val_score": pk_auc,
            "ck_val_score": ck_auc,
            "dual_input_dim": float(in_dim),
            "n_samples": float(n),
        }

    def calibrate_conformal_risk_threshold(
        self,
        p_pk_vals: Sequence[float] | np.ndarray,
        p_ck_vals: Sequence[float] | np.ndarray,
        y_pk_true: Sequence[int] | np.ndarray,
        y_ck_true: Sequence[int] | np.ndarray,
        *,
        answers_equivalent: Sequence[bool] | None = None,
        target_risk: float = 0.15,
        ambiguity_delta: float | None = None,
        objective: str = "conformal_risk",
    ) -> dict[str, float]:
        """Select ``tau_pk = tau_ck`` satisfying ``Risk(answered) <= target_risk`` or max utility."""
        p_pk = np.asarray(list(p_pk_vals), dtype=np.float64)
        p_ck = np.asarray(list(p_ck_vals), dtype=np.float64)
        y_pk = np.asarray(list(y_pk_true), dtype=np.int64)
        y_ck = np.asarray(list(y_ck_true), dtype=np.int64)
        n = len(p_pk)
        if n == 0 or len(p_ck) != n or len(y_pk) != n or len(y_ck) != n:
            raise ValueError("Conformal calibration inputs must be non-empty and matching in length.")
        delta = self.ambiguity_delta if ambiguity_delta is None else float(ambiguity_delta)
        equiv = (
            np.asarray(list(answers_equivalent), dtype=bool)
            if answers_equivalent is not None
            else (y_pk == y_ck)
        )

        rows: list[dict[str, float]] = []
        for tau in np.linspace(0.15, 0.90, 76):
            n_right = 0
            n_wrong = 0
            n_abst = 0
            for i in range(n):
                pk_ok = p_pk[i] >= tau
                ck_ok = p_ck[i] >= tau
                if not pk_ok and not ck_ok:
                    n_abst += 1
                elif pk_ok and ck_ok:
                    if (not equiv[i]) and abs(p_pk[i] - p_ck[i]) < delta:
                        n_abst += 1
                    elif (not equiv[i]) and p_pk[i] > p_ck[i]:
                        n_right += int(y_pk[i] == 1)
                        n_wrong += int(y_pk[i] == 0)
                    else:
                        n_right += int(y_ck[i] == 1)
                        n_wrong += int(y_ck[i] == 0)
                elif pk_ok:
                    n_right += int(y_pk[i] == 1)
                    n_wrong += int(y_pk[i] == 0)
                else:
                    n_right += int(y_ck[i] == 1)
                    n_wrong += int(y_ck[i] == 0)

            n_ans = n_right + n_wrong
            cov = n_ans / n
            # Finite-sample conservative risk estimate: (wrong + 1) / (answered + 1)
            conformal_risk = (n_wrong + 1.0) / (n_ans + 1.0)
            emp_risk = n_wrong / max(1, n_ans) if n_ans > 0 else 0.0
            sel_score = (n_right - n_wrong) / n
            rows.append(
                {
                    "tau": float(tau),
                    "coverage": cov,
                    "empirical_risk": emp_risk,
                    "conformal_risk": conformal_risk,
                    "selective_score": sel_score,
                }
            )

        chosen: dict[str, float] | None = None
        if objective == "conformal_risk":
            feasible = [r for r in rows if r["coverage"] > 0.0 and r["conformal_risk"] <= target_risk]
            if feasible:
                # Among conformal-safe thresholds, pick highest coverage (breaking ties by selective score).
                chosen = max(feasible, key=lambda r: (r["coverage"], r["selective_score"]))
        if chosen is None:
            chosen = max(rows, key=lambda r: (r["selective_score"], -r["empirical_risk"]))

        self.tau_pk = float(chosen["tau"])
        self.tau_ck = float(chosen["tau"])
        return dict(chosen)

    def calibrate_dissonance_threshold(
        self,
        grounded_d_e: Sequence[float],
        conflict_d_e: Sequence[float],
        *,
        upper_quantile_guard: float = 0.98,
    ) -> float:
        """Select ``tau_dissonance`` as an extreme-outlier guard when ``W_c`` is calibrated."""
        g_vals = np.asarray(list(grounded_d_e), dtype=np.float64)
        c_vals = np.asarray(list(conflict_d_e), dtype=np.float64)
        if len(g_vals) == 0 or len(c_vals) == 0:
            raise ValueError("Need non-empty grounded_d_e and conflict_d_e distributions.")

        candidates = np.unique(np.concatenate([g_vals, c_vals]))
        best_tau = float(0.5 * (np.mean(g_vals) + np.mean(c_vals)))
        best_score = -1.0
        for tau in candidates:
            tpr = float(np.mean(c_vals > tau))
            tnr = float(np.mean(g_vals <= tau))
            bal_acc = 0.5 * (tpr + tnr)
            if bal_acc > best_score:
                best_score = bal_acc
                best_tau = float(tau)

        if self.is_conflict_calibrated:
            guard_tau = float(np.quantile(g_vals, upper_quantile_guard))
            best_tau = max(best_tau, guard_tau)

        self.tau_dissonance = float(np.clip(best_tau, 0.0, 2.0))
        return self.tau_dissonance

    def save(self, path: str | Path = DEFAULT_DETECTOR_ARTIFACT) -> Path:
        """Persist detector weights, PCA/scaler transforms, dual MLPs, and thresholds."""
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        is_mc = self.is_multiclass_conflict and isinstance(self.b_c, torch.Tensor)
        payload: dict[str, Any] = {
            "hidden_dim": self.hidden_dim,
            "w_p": self.w_p.detach().float().cpu(),
            "b_p": self.b_p,
            "w_c": self.w_c.detach().float().cpu(),
            "b_c": 0.0 if is_mc else float(self.b_c),
            "b_c_vec": self.b_c.detach().float().cpu() if is_mc else torch.empty(0),
            "n_conflict_classes": self.n_conflict_classes,
            "conflict_scalar_dim": self.conflict_scalar_dim,
            "tau_dissonance": self.tau_dissonance,
            "tau_param": self.tau_param,
            "tau_conflict": self.tau_conflict,
            "tau_unans": self.tau_unans,
            "tau_qc": self.tau_qc,
            "tau_pk": self.tau_pk,
            "tau_ck": self.tau_ck,
            "ambiguity_delta": self.ambiguity_delta,
            "tau_alpha": self.tau_alpha,
            "base_steering_scale": self.base_steering_scale,
            "conflict_temp": self.conflict_temp,
            "enable_q0_param_floor": self.enable_q0_param_floor,
            "strict_q0_abstain": self.strict_q0_abstain,
            "is_calibrated": self.is_calibrated,
            "is_conflict_calibrated": self.is_conflict_calibrated,
            "res_pca_mean": self.res_pca_mean,
            "res_pca_components": self.res_pca_components,
            "scalar_mean": self.scalar_mean,
            "scalar_scale": self.scalar_scale,
            "is_dual_belief_calibrated": self.is_dual_belief_calibrated,
            "dual_input_dim": self.dual_input_dim,
            "dual_feat_mean": self.dual_feat_mean,
            "dual_feat_scale": self.dual_feat_scale,
            "pk_mlp_state": self.pk_mlp.state_dict() if self.pk_mlp is not None else None,
            "ck_mlp_state": self.ck_mlp.state_dict() if self.ck_mlp is not None else None,
        }
        torch.save(payload, out)
        return out

    @classmethod
    def load(cls, path: str | Path = DEFAULT_DETECTOR_ARTIFACT) -> "LatentConflictDetector":
        """Load a saved conflict detector configuration (legacy or upgraded)."""
        in_path = Path(path)
        if not in_path.exists():
            raise FileNotFoundError(f"Detector artifact not found: {in_path}")
        payload = torch.load(in_path, map_location="cpu", weights_only=True)
        has_conflict = bool(payload.get("is_conflict_calibrated", False)) and ("w_c" in payload)
        w_c = payload["w_c"] if has_conflict else None
        n_classes = int(payload.get("n_conflict_classes", 2))
        b_c_vec = payload.get("b_c_vec")
        if has_conflict and n_classes == 3 and isinstance(b_c_vec, torch.Tensor) and b_c_vec.numel() == 3:
            b_c_val: float | torch.Tensor = b_c_vec
        else:
            b_c_val = float(payload.get("b_c", 0.0))

        tau_conf = float(payload.get("tau_conflict", 0.5))
        detector = cls(
            hidden_dim=int(payload["hidden_dim"]),
            w_p=payload["w_p"],
            b_p=float(payload["b_p"]),
            w_c=w_c,
            b_c=b_c_val,
            tau_dissonance=float(payload["tau_dissonance"]),
            tau_param=float(payload["tau_param"]),
            tau_conflict=tau_conf,
            tau_unans=float(payload.get("tau_unans", tau_conf)),
            tau_qc=float(payload.get("tau_qc", tau_conf)),
            tau_pk=float(payload.get("tau_pk", 0.5)),
            tau_ck=float(payload.get("tau_ck", 0.5)),
            ambiguity_delta=float(payload.get("ambiguity_delta", 0.10)),
            tau_alpha=float(payload["tau_alpha"]),
            base_steering_scale=float(payload["base_steering_scale"]),
            conflict_scalar_dim=int(payload.get("conflict_scalar_dim", CONFLICT_SCALAR_DIM)),
            res_pca_mean=payload.get("res_pca_mean"),
            res_pca_components=payload.get("res_pca_components"),
            scalar_mean=payload.get("scalar_mean"),
            scalar_scale=payload.get("scalar_scale"),
            conflict_temp=float(payload.get("conflict_temp", 1.0)),
            enable_q0_param_floor=bool(payload.get("enable_q0_param_floor", False)),
            strict_q0_abstain=bool(payload.get("strict_q0_abstain", True)),
        )
        detector.is_calibrated = bool(payload.get("is_calibrated", True))
        detector.is_conflict_calibrated = has_conflict

        if bool(payload.get("is_dual_belief_calibrated", False)):
            d_dim = int(payload.get("dual_input_dim", 0))
            pk_st = payload.get("pk_mlp_state")
            ck_st = payload.get("ck_mlp_state")
            if d_dim > 0 and isinstance(pk_st, dict) and isinstance(ck_st, dict):
                pk_mlp = DualBeliefMLP(input_dim=d_dim)
                ck_mlp = DualBeliefMLP(input_dim=d_dim)
                pk_mlp.load_state_dict(pk_st)
                ck_mlp.load_state_dict(ck_st)
                pk_mlp.eval()
                ck_mlp.eval()
                detector.pk_mlp = pk_mlp
                detector.ck_mlp = ck_mlp
                detector.dual_input_dim = d_dim
                detector.dual_feat_mean = payload.get("dual_feat_mean")
                detector.dual_feat_scale = payload.get("dual_feat_scale")
                detector.is_dual_belief_calibrated = True
        return detector
