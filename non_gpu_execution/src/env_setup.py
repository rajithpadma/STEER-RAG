"""Environment confinement for non_gpu_execution (Zero C-Drive Rule).

Keeps all artifacts inside ``F:\\STEER-RAG\\non_gpu_execution\\artifacts`` while
sharing the portable cache tree at ``F:\\STEER-RAG\\.cache`` and reading
``data_corpus`` / ``SABER-GRAB`` read-only from the parent workspace.
"""

from __future__ import annotations

import os
from pathlib import Path

NON_GPU_ROOT = Path(__file__).resolve().parent.parent
WORKSPACE_ROOT = NON_GPU_ROOT.parent


def configure_usb_environment(workspace_root: str | Path | None = None) -> Path:
    """Redirect Hugging Face, PyTorch, Pip, and Temp caches under ``WORKSPACE_ROOT/.cache``."""
    root = Path(workspace_root).resolve() if workspace_root is not None else WORKSPACE_ROOT
    cache_root = root / ".cache"

    hf_home = cache_root / "huggingface"
    hf_hub = hf_home / "hub"
    hf_datasets = hf_home / "datasets"
    torch_home = cache_root / "torch"
    pip_cache = cache_root / "pip"
    tmp_dir = cache_root / "tmp"

    for directory in (hf_home, hf_hub, hf_datasets, torch_home, pip_cache, tmp_dir, NON_GPU_ROOT / "artifacts"):
        directory.mkdir(parents=True, exist_ok=True)

    env_map = {
        "HF_HOME": str(hf_home),
        "HF_HUB_CACHE": str(hf_hub),
        "TRANSFORMERS_CACHE": str(hf_hub),
        "HF_DATASETS_CACHE": str(hf_datasets),
        "TORCH_HOME": str(torch_home),
        "PIP_CACHE_DIR": str(pip_cache),
        "TEMP": str(tmp_dir),
        "TMP": str(tmp_dir),
        "HF_HUB_DISABLE_SYMLINKS_WARNING": "1",
        "HF_HUB_DISABLE_XET": "1",
    }
    for key, value in env_map.items():
        os.environ[key] = value

    return root


def assert_zero_c_drive_env(workspace_root: str | Path | None = None) -> None:
    """Verify all cache environment variables reside inside the portable USB workspace."""
    root = Path(workspace_root).resolve() if workspace_root is not None else WORKSPACE_ROOT
    for var in ("HF_HOME", "HF_HUB_CACHE", "TORCH_HOME", "PIP_CACHE_DIR", "TEMP", "TMP"):
        raw_val = os.environ.get(var)
        if not raw_val:
            raise RuntimeError(f"Zero C-Drive violation: environment variable {var!r} is unset.")
        resolved = Path(raw_val).resolve()
        if resolved.drive.upper() == "C:" and root.drive.upper() != "C:":
            raise RuntimeError(f"Zero C-Drive violation: {var}={resolved} points to C: drive.")
        try:
            resolved.relative_to(root)
        except ValueError as exc:
            raise RuntimeError(
                f"Storage isolation violation: {var}={resolved} is outside {root}."
            ) from exc
