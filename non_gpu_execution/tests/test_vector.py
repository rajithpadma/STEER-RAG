"""Phase 2 Backward Verification (Non-GPU CPU): Contrastive SVD Vector Derivation."""

from __future__ import annotations

import sys
from pathlib import Path

NON_GPU_ROOT = Path(__file__).resolve().parent.parent
if str(NON_GPU_ROOT) not in sys.path:
    sys.path.insert(0, str(NON_GPU_ROOT))

from src.env_setup import WORKSPACE_ROOT, configure_usb_environment

configure_usb_environment(WORKSPACE_ROOT)

import torch

from src.engine.vector_builder import (
    DEFAULT_STEER_VECTOR_PATH,
    MAX_VECTOR_BYTES,
    SVDSteeringVectorBuilder,
    load_contrastive_pairs,
    load_steering_vector,
)
from src.models.loader import DEFAULT_CPU_MODEL, load_cpu_model


def test_steering_vector() -> None:
    """Synthetic SVD check + real 200-pair extraction on Qwen2.5-0.5B-Instruct (CPU)."""
    builder = SVDSteeringVectorBuilder(hidden_dim=896)
    gold_acts = [torch.randn(10, 896) for _ in range(50)]
    mis_acts = [torch.randn(10, 896) for _ in range(50)]

    v_synth = builder.compute_steering_vector(gold_acts, mis_acts)
    norm_synth = torch.norm(v_synth.float()).item()
    assert abs(norm_synth - 1.0) < 1e-4, f"Steering vector must have unit norm, got {norm_synth}"

    pairs = load_contrastive_pairs(max_pairs=200)
    assert len(pairs) == 200

    model, tokenizer = load_cpu_model(DEFAULT_CPU_MODEL, local_files_only=True)
    v_real, saved_path = builder.build_from_model(
        model,
        tokenizer,
        pairs=pairs,
        output_path=DEFAULT_STEER_VECTOR_PATH,
    )
    norm_real = torch.norm(v_real.float()).item()
    size_bytes = saved_path.stat().st_size

    assert abs(norm_real - 1.0) < 1e-4, f"Real SVD vector norm={norm_real}"
    assert size_bytes < MAX_VECTOR_BYTES, f"Artifact {size_bytes} B >= 15 KB!"
    reloaded = load_steering_vector(saved_path)
    assert torch.allclose(reloaded, v_real, atol=1e-6)
    print(
        f"Phase 2 CPU Verification Passed: 200-pair v_steer unit_norm={norm_real:.6f}, "
        f"size={size_bytes} B (< {MAX_VECTOR_BYTES} B)."
    )


if __name__ == "__main__":
    test_steering_vector()
