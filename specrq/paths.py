"""Resolved paths of configs/defaults.toml [paths] (and any other config value), through tools/cfg.py.

Resolution is tools/cfg.py's: defaults -> [hosts.<host>] -> preset (env SR_PRESET) -> env SR_<SECTION>_<KEY>, with
${section.key} / ${REPO} expanded. The config is resolved once per process, at the first call, and cached.

API:
  get(key) -> value      "model" = paths.model (a str); a dotted key reads any section, e.g. get("envs.torch_py")
  config() -> dict       the whole resolved config (shared and cached: do not modify it)
  cfg_module()           tools/cfg.py as a module (load / cfg_hash / get / ...), loaded once
Use (experiments; the repo root must be on sys.path):
  from specrq import paths as SP
  MODEL = SP.get("model")
CLI:  python -m specrq.paths  prints every resolved paths.<key>.
"""
from __future__ import annotations

import functools
import importlib.util
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


@functools.lru_cache(maxsize=None)
def cfg_module():
    spec = importlib.util.spec_from_file_location("specrq_cfg", REPO / "tools" / "cfg.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


@functools.lru_cache(maxsize=None)
def config():
    return cfg_module().load()


def get(key):
    return cfg_module().get(config(), key if "." in key else f"paths.{key}")


if __name__ == "__main__":
    for k, v in config()["paths"].items():
        print(f"{k} = {v}")
