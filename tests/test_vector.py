"""Phase 2 Backward Verification: Contrastive SVD Steering Vector Derivation."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.env_setup import configure_usb_environment

configure_usb_environment(PROJECT_ROOT)

import pytest
import torch

from src.engine.vector_builder import (
    MAX_VECTOR_BYTES,
    SVDSteeringVectorBuilder,
    load_contrastive_pairs,
    load_steering_vector,
)


def test_steering_vector(tmp_path: Path | None = None) -> None:
    """Backward check matching STEER_RAG_MASTER_EXECUTION_SPEC.md plus file size check."""
    builder = SVDSteeringVectorBuilder(hidden_dim=2048)
    gold_acts = [torch.randn(10, 2048) for _ in range(50)]
    mis_acts = [torch.randn(10, 2048) for _ in range(50)]

    v_steer = builder.compute_steering_vector(gold_acts, mis_acts)
    norm = torch.norm(v_steer.float()).item()
    assert abs(norm - 1.0) < 1e-4, f"Steering vector must have unit norm, got {norm}"

    out_dir = tmp_path if tmp_path is not None else (PROJECT_ROOT / ".cache" / "tmp")
    vec_file = out_dir / "test_v_steer_qwen3b.pt"
    saved = builder.save_steering_vector(v_steer, output_path=vec_file)
    size_bytes = saved.stat().st_size
    assert size_bytes < MAX_VECTOR_BYTES, f"Vector file size {size_bytes} B >= 15 KB!"

    reloaded = load_steering_vector(saved)
    assert torch.allclose(reloaded, v_steer, atol=1e-6)
    print(
        f"Phase 2 Verification Passed: unit norm={norm:.6f}, "
        f"file_size={size_bytes} B (< {MAX_VECTOR_BYTES} B)."
    )


def test_svd_recovers_planted_contrastive_direction_200_pairs(tmp_path: Path) -> None:
    """Verify 200 contrastive pairs recover the true semantic shift direction."""
    torch.manual_seed(42)
    hidden_dim = 2048
    true_dir = torch.randn(hidden_dim)
    true_dir = true_dir / torch.linalg.norm(true_dir)

    builder = SVDSteeringVectorBuilder(hidden_dim=hidden_dim)
    mis_acts = [torch.randn(hidden_dim) * 0.1 for _ in range(200)]
    gold_acts = [m + 3.0 * true_dir + torch.randn(hidden_dim) * 0.05 for m in mis_acts]

    v_steer = builder.compute_steering_vector(gold_acts, mis_acts)
    cos_sim = float(torch.dot(v_steer, true_dir).item())
    assert cos_sim > 0.99, f"Expected canonical alignment > 0.99, got {cos_sim:.4f}"
    assert abs(float(torch.linalg.norm(v_steer).item()) - 1.0) < 1e-5

    saved = builder.save_steering_vector(v_steer, tmp_path / "v_steer_200.pt")
    assert saved.stat().st_size < MAX_VECTOR_BYTES


def test_variable_length_and_error_handling() -> None:
    """Verify variable-length pooling and defensive errors on invalid inputs."""
    builder = SVDSteeringVectorBuilder(hidden_dim=2048, pooling="last")
    gold_var = [torch.randn(7, 2048), torch.randn(13, 2048)]
    mis_var = [torch.randn(9, 2048), torch.randn(5, 2048)]
    v_steer = builder.compute_steering_vector(gold_var, mis_var)
    assert abs(float(torch.linalg.norm(v_steer).item()) - 1.0) < 1e-5

    with pytest.raises(ValueError, match="non-empty"):
        builder.compute_steering_vector([], [])
    with pytest.raises(ValueError, match="Mismatched pair counts"):
        builder.compute_steering_vector([torch.randn(2048)], [torch.randn(2048), torch.randn(2048)])
    with pytest.raises(ValueError, match="identically zero"):
        same = [torch.ones(2048) for _ in range(4)]
        builder.compute_steering_vector(same, same)


def test_load_200_disjoint_contrastive_pairs() -> None:
    """Verify 200 paired supportive/conflicting records load round-robin across datasets."""
    pairs = load_contrastive_pairs(max_pairs=200)
    assert len(pairs) == 200
    assert all(p["question"] and p["gold_context"] and p["misleading_context"] for p in pairs)
    assert all(p["gold_context"] != p["misleading_context"] for p in pairs)
    sources = {p["source_file"] for p in pairs if "source_file" in p}
    assert "nq-huang.jsonl" in sources
    assert "confiqa-qa.jsonl" in sources
    assert "conflictbank-pilot10k.jsonl" in sources


def test_leak_free_pairs_and_2560d_vector_size(tmp_path: Path) -> None:
    """Verify eval questions are filtered and 2560-D Qwen3-4B vector stays under 15 KB."""
    from src.engine.vector_builder import _load_eval_question_set

    pairs = load_contrastive_pairs(max_pairs=350, exclude_eval_overlap=True)
    eval_qs = _load_eval_question_set()
    assert len(pairs) >= 300
    assert not ({p["question"].strip().lower() for p in pairs} & eval_qs)

    expanded = load_contrastive_pairs(
        max_pairs=400, exclude_eval_overlap=True, include_all_conflicts_per_item=True
    )
    cb_expanded = [p for p in expanded if p.get("source_file") == "conflictbank-pilot10k.jsonl"]
    assert len(cb_expanded) >= 70
    assert all("group_id" in p for p in expanded)

    v_2560 = torch.randn(2560)
    v_2560 = v_2560 / torch.linalg.norm(v_2560)
    saved = SVDSteeringVectorBuilder(hidden_dim=2560).save_steering_vector(
        v_2560, output_path=tmp_path / "v_steer_qwen3_4b.pt"
    )
    assert saved.stat().st_size < MAX_VECTOR_BYTES


if __name__ == "__main__":
    test_steering_vector()
    test_load_200_disjoint_contrastive_pairs()
