"""Shared helpers. Markers (pyproject.toml): gpu / model / bundle. `pytest -m "not gpu"` runs on any machine; tests whose
inputs are missing (model weights, input bundle) SKIP with the reason instead of failing."""
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))


def run(cmd, timeout=600, env=None):
    """run a command in the repo root with the current interpreter's env -> (rc, stdout + stderr, seconds)"""
    t0 = time.time()
    p = subprocess.run(cmd, cwd=REPO, capture_output=True, text=True, timeout=timeout,
                       env={**os.environ, "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS", "8"), **(env or {})})
    return p.returncode, p.stdout + p.stderr, time.time() - t0


def need_path(path, what):
    if not Path(path).exists():
        pytest.skip(f"{what} missing: {path}")


def need_gpu():
    import torch
    if not torch.cuda.is_available():
        pytest.skip("no CUDA GPU visible")
