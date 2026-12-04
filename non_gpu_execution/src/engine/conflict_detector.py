"""Latent Dissonance & Calibrated Tri-State Gate for non_gpu_execution."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression

from src.env_setup import NON_GPU_ROOT

DEFAULT_DETECTOR_ARTIFACT = NON_GPU_ROOT / "artifacts" / "conflict_gate_qwen05b.pt"


class TriStateAction(str, Enum):
    GROUNDED = "GROUNDED"
    STEER = "STEER"
    EARLY_EXIT = "EARLY_EXIT"


@dataclass(frozen=True)
class GateDecision:
    action: TriStateAction
    d_e: float
    p_param: float
    e_proj: float
    alpha: float | None
    steering_scale: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "action": self.action.value,
            "d_e": self.d_e,
            "p_param": self.p_param,
            "e_proj": self.e_proj,
            "alpha": self.alpha,
            "steering_scale": self.steering_scale,
        }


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


class LatentConflictDetector:
    """Computes ``D_E = 1 - CosSim(h_q, h_ctx)`` and ``P_param = Sigmoid(W_p * h_q)``."""

    def __init__(
        self,
        hidden_dim: int = 896,
        *,
        w_p: torch.Tensor | None = None,
        b_p: float = 0.0,
        tau_dissonance: float = 0.5,
        tau_param: float = 0.5,
        tau_alpha: float = 0.0,
        base_steering_scale: float = 1.5,
    ) -> None:
        if hidden_dim <= 0:
            raise ValueError(f"hidden_dim must be positive, got {hidden_dim}.")
        if not (0.0 <= tau_dissonance <= 2.0):
            raise ValueError(f"tau_dissonance must be in [0, 2], got {tau_dissonance}.")
        if not (0.0 <= tau_param <= 1.0):
            raise ValueError(f"tau_param must be in [0, 1], got {tau_param}.")
        if tau_alpha < 0.0:
            raise ValueError(f"tau_alpha must be non-negative, got {tau_alpha}.")

        self.hidden_dim = int(hidden_dim)
        self.tau_dissonance = float(tau_dissonance)
        self.tau_param = float(tau_param)
        self.tau_alpha = float(tau_alpha)
        self.base_steering_scale = float(base_steering_scale)

        if w_p is None:
            self.w_p = torch.zeros(self.hidden_dim, dtype=torch.float32)
            self.is_calibrated = False
        else:
            w = w_p.detach().float().cpu().reshape(-1)
            if w.shape[0] != self.hidden_dim or not torch.isfinite(w).all():
                raise ValueError("Invalid w_p shape or non-finite values.")
            self.w_p = w
            self.is_calibrated = True
        self.b_p = float(b_p)

    def compute_dissonance(self, h_q: torch.Tensor, h_ctx: torch.Tensor) -> tuple[float, float]:
        q_vec = _normalize_1d_state(h_q, "h_q", self.hidden_dim)
        c_vec = _normalize_1d_state(h_ctx, "h_ctx", self.hidden_dim)
        cos_sim = float(F.cosine_similarity(q_vec.unsqueeze(0), c_vec.unsqueeze(0)).clamp(-1.0, 1.0).item())
        d_e = 1.0 - cos_sim

        q_unit = q_vec / (torch.linalg.norm(q_vec) + 1e-12)
        proj = torch.dot(c_vec, q_unit) * q_unit
        e_proj = float(torch.sum((c_vec - proj) ** 2).item()) / (float(torch.sum(c_vec ** 2).item()) + 1e-12)
        return d_e, e_proj

    def compute_parametric_prior(self, h_q: torch.Tensor) -> float:
        q_vec = _normalize_1d_state(h_q, "h_q", self.hidden_dim)
        q_unit = q_vec / (torch.linalg.norm(q_vec) + 1e-12)
        return float(torch.sigmoid(torch.dot(self.w_p, q_unit) + self.b_p).item())

    def route(
        self,
        h_q: torch.Tensor,
        h_ctx: torch.Tensor,
        *,
        has_context: bool = True,
        alpha: float | None = None,
    ) -> GateDecision:
        d_e, e_proj = self.compute_dissonance(h_q, h_ctx)
        p_param = self.compute_parametric_prior(h_q)

        if not has_context:
            action = TriStateAction.EARLY_EXIT if p_param < self.tau_param else TriStateAction.GROUNDED
            return GateDecision(action=action, d_e=d_e, p_param=p_param, e_proj=e_proj, alpha=alpha, steering_scale=0.0)

        weak_attribution = (alpha is not None) and (self.tau_alpha > 0.0) and (alpha < self.tau_alpha)
        high_dissonance = d_e > self.tau_dissonance

        if not high_dissonance and not weak_attribution:
            action = TriStateAction.GROUNDED
            scale = 0.0
        elif p_param >= self.tau_param:
            action = TriStateAction.STEER
            scale = self.base_steering_scale * p_param
        else:
            action = TriStateAction.EARLY_EXIT
            scale = 0.0

        return GateDecision(
            action=action,
            d_e=d_e,
            p_param=p_param,
            e_proj=e_proj,
            alpha=alpha,
            steering_scale=scale,
        )

    def fit_parametric_probe(
        self,
        h_q_samples: Sequence[torch.Tensor] | torch.Tensor | np.ndarray,
        pk_labels: Sequence[int] | np.ndarray,
        *,
        c_reg: float = 0.5,
        seed: int = 42,
    ) -> dict[str, float]:
        if isinstance(h_q_samples, torch.Tensor):
            x_mat = h_q_samples.detach().float().cpu().numpy()
        elif isinstance(h_q_samples, np.ndarray):
            x_mat = np.asarray(h_q_samples, dtype=np.float32)
        else:
            x_mat = np.stack(
                [_normalize_1d_state(t, "h_q_sample", self.hidden_dim).numpy() for t in h_q_samples],
                axis=0,
            )

        y = np.asarray(list(pk_labels), dtype=np.int64)
        if x_mat.ndim != 2 or x_mat.shape[1] != self.hidden_dim:
            raise ValueError(f"Expected [N, {self.hidden_dim}], got {x_mat.shape}.")
        if len(y) != x_mat.shape[0] or len(y) < 4 or len(set(y.tolist())) < 2:
            raise ValueError("Need >= 4 samples containing both classes 0 and 1.")

        norms = np.linalg.norm(x_mat, axis=1, keepdims=True)
        x_unit = x_mat / np.where(norms > 1e-12, norms, 1.0)
        clf = LogisticRegression(
            C=c_reg,
            class_weight="balanced",
            max_iter=1000,
            random_state=seed,
        )
        clf.fit(x_unit, y)

        w_fit = clf.coef_[0].astype(np.float32)
        b_fit = float(clf.intercept_[0])
        self.w_p = torch.from_numpy(w_fit)
        self.b_p = b_fit
        self.is_calibrated = True

        probs = 1.0 / (1.0 + np.exp(-np.clip(x_unit @ w_fit + b_fit, -50.0, 50.0)))
        return {"train_accuracy": float(np.mean((probs >= 0.5) == (y == 1))), "n_samples": float(len(y))}

    def calibrate_dissonance_threshold(
        self,
        grounded_d_e: Sequence[float],
        conflict_d_e: Sequence[float],
    ) -> float:
        g_vals = np.asarray(list(grounded_d_e), dtype=np.float64)
        c_vals = np.asarray(list(conflict_d_e), dtype=np.float64)
        if len(g_vals) == 0 or len(c_vals) == 0:
            raise ValueError("Need non-empty grounded_d_e and conflict_d_e.")

        candidates = np.unique(np.concatenate([g_vals, c_vals]))
        best_tau = float(0.5 * (np.mean(g_vals) + np.mean(c_vals)))
        best_score = -1.0
        for tau in candidates:
            bal_acc = 0.5 * (float(np.mean(c_vals > tau)) + float(np.mean(g_vals <= tau)))
            if bal_acc > best_score:
                best_score = bal_acc
                best_tau = float(tau)
        self.tau_dissonance = float(np.clip(best_tau, 0.0, 2.0))
        return self.tau_dissonance

    def save(self, path: str | Path = DEFAULT_DETECTOR_ARTIFACT) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "hidden_dim": self.hidden_dim,
                "w_p": self.w_p.detach().float().cpu(),
                "b_p": self.b_p,
                "tau_dissonance": self.tau_dissonance,
                "tau_param": self.tau_param,
                "tau_alpha": self.tau_alpha,
                "base_steering_scale": self.base_steering_scale,
                "is_calibrated": self.is_calibrated,
            },
            out,
        )
        return out

    @classmethod
    def load(cls, path: str | Path = DEFAULT_DETECTOR_ARTIFACT) -> "LatentConflictDetector":
        in_path = Path(path)
        if not in_path.exists():
            raise FileNotFoundError(f"Detector artifact not found: {in_path}")
        payload = torch.load(in_path, map_location="cpu", weights_only=True)
        detector = cls(
            hidden_dim=int(payload["hidden_dim"]),
            w_p=payload["w_p"],
            b_p=float(payload["b_p"]),
            tau_dissonance=float(payload["tau_dissonance"]),
            tau_param=float(payload["tau_param"]),
            tau_alpha=float(payload["tau_alpha"]),
            base_steering_scale=float(payload["base_steering_scale"]),
        )
        detector.is_calibrated = bool(payload.get("is_calibrated", True))
        return detector
