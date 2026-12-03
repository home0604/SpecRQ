"""Smoke test of a fresh clone: a thin runner over the pytest suite in tests/ (the checks moved there, 2026-12-03).

Parts (-> tests) and what they need:
  config   repo only               tests/test_config.py   resolved [paths] (paths outside data / models / repo: warning)
  vq       repo only (CPU)         tests/test_vq.py       specrq.vq codec round trips on synthetic data
  imports  repo + env              tests/test_imports.py  framework imports, backend registry, driver --help, benchmarks/
                                                          wrappers' --help identity
  plugins  repo + env (CPU)        tests/test_plugins.py  load_plugins (env / flag) and the example backend + tau view
  eval     bundle results_tables   tests/test_bundle.py::test_eval_selftest   (SPECRQ_RESULTS -> bundle; else SKIP)
  tau      bundle codebook         tests/test_bundle.py::test_tau_selftest    bmu_tau.py --selftest
  model    model dir               tests/test_bundle.py::test_model_dir      config.json + tokenizer of paths.model
  kernel   bundle + GPU            tests/test_gpu.py::test_vqb_kernel_selftest   VQ attention kernel build + selftest
  example  bundle + model + GPU    tests/test_gpu.py::test_quickstart_example_backend   quick start with the plug-in
Usage: python tools/share_smoke.py [--cpu] [--only part ...] [-- extra pytest args]
       (= python -m pytest tests [-m "not gpu"] ...; needs pytest: pip install -e ".[test]")
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
PARTS = {"config": "tests/test_config.py", "vq": "tests/test_vq.py", "imports": "tests/test_imports.py",
         "plugins": "tests/test_plugins.py", "eval": "tests/test_bundle.py::test_eval_selftest",
         "tau": "tests/test_bundle.py::test_tau_selftest", "model": "tests/test_bundle.py::test_model_dir",
         "kernel": "tests/test_gpu.py::test_vqb_kernel_selftest",
         "example": "tests/test_gpu.py::test_quickstart_example_backend"}


def main():
    argv = sys.argv[1:]
    extra = argv[argv.index("--") + 1:] if "--" in argv else []
    argv = argv[:argv.index("--")] if "--" in argv else argv
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cpu", action="store_true", help="skip the GPU parts (pytest -m 'not gpu')")
    ap.add_argument("--only", nargs="+", choices=list(PARTS))
    a = ap.parse_args(argv)
    try:
        import pytest  # noqa: F401
    except ImportError:
        sys.exit("share_smoke: pytest is not installed in this env (pip install -e \".[test]\" or pip install pytest)")
    cmd = [sys.executable, "-m", "pytest", "-v"] + ([PARTS[p] for p in a.only] if a.only else ["tests"])
    if a.cpu:
        cmd += ["-m", "not gpu"]
    print(" ".join(cmd), flush=True)
    sys.exit(subprocess.run(cmd + extra, cwd=REPO).returncode)


if __name__ == "__main__":
    main()
