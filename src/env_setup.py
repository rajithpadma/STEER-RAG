"""Zero C-Drive environment isolation helpers for STEER-RAG.

Importing and calling ``configure_usb_environment()`` prior to importing
``torch``, ``transformers``, or ``datasets`` guarantees all model weights,
tokenizers, datasets, and temporary artifacts remain confined to the project
directory on the portable drive.
"""

from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def configure_usb_environment(project_root: str | Path | None = None) -> Path:
    """Redirect Hugging Face, PyTorch, Pip, and Temp caches under project root.

    Args:
        project_root: Optional override for the project root directory.
            Defaults to the repository root containing ``src/``.

    Returns:
        Resolved ``Path`` to the project root.
    """
    root = Path(project_root).resolve() if project_root is not None else PROJECT_ROOT
    cache_root = root / ".cache"

    hf_home = cache_root / "huggingface"
    hf_hub = hf_home / "hub"
    hf_datasets = hf_home / "datasets"
    torch_home = cache_root / "torch"
    pip_cache = cache_root / "pip"
    tmp_dir = cache_root / "tmp"

    for directory in (hf_home, hf_hub, hf_datasets, torch_home, pip_cache, tmp_dir):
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
    }
    for key, value in env_map.items():
        os.environ[key] = value

    return root


def assert_zero_c_drive_env(project_root: str | Path | None = None) -> None:
    """Assert that all active cache environment variables stay inside project root.

    Raises:
        RuntimeError: If any cache environment variable points outside the
            project root or onto the ``C:`` drive.
    """
    root = Path(project_root).resolve() if project_root is not None else PROJECT_ROOT
    required_vars = (
        "HF_HOME",
        "HF_HUB_CACHE",
        "TORCH_HOME",
        "PIP_CACHE_DIR",
        "TEMP",
        "TMP",
    )
    for var in required_vars:
        raw_val = os.environ.get(var)
        if not raw_val:
            raise RuntimeError(f"Zero C-Drive violation: environment variable {var!r} is unset.")
        resolved = Path(raw_val).resolve()
        if resolved.drive.upper() == "C:" and root.drive.upper() != "C:":
            raise RuntimeError(
                f"Zero C-Drive violation: {var}={resolved} points to C: drive."
            )
        try:
            resolved.relative_to(root)
        except ValueError as exc:
            raise RuntimeError(
                f"Storage isolation violation: {var}={resolved} is outside {root}."
            ) from exc
