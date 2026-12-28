"""Deterministic seeding and run provenance helpers."""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import random
import subprocess
from typing import Any

import numpy as np


def seed_everything(seed: int, deterministic_torch: bool = False) -> None:
    """Seed Python, NumPy, and (if installed) PyTorch RNGs."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        if deterministic_torch:
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
            with contextlib.suppress(Exception):
                torch.use_deterministic_algorithms(True, warn_only=True)
    except ImportError:
        pass


def get_git_sha() -> str:
    """Return current HEAD commit SHA, or 'unknown' outside a git repository."""
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        )
        return out.strip()
    except Exception:
        return "unknown"


def config_hash(payload: dict[str, Any]) -> str:
    """Stable short SHA-256 hash of a JSON-serializable configuration dict."""
    serialized = json.dumps(payload, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(serialized).hexdigest()[:12]
