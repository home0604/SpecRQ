"""configs/defaults.toml resolution (specrq.paths / tools/cfg.py); repo only."""
import warnings

from conftest import REPO, run


def test_paths_resolve():
    from specrq import paths as SP
    c = SP.config()
    P = c["paths"]
    for k in ("data", "models", "model", "cb_dir", "e2e_real", "temp"):
        assert isinstance(P[k], str) and P[k], k
    roots = [P["data"], P["models"], str(REPO)]
    outside = {k: v for k, v in P.items() if isinstance(v, str) and v and not any(v == r or v.startswith(r + "/")
                                                                                   for r in roots)}
    if outside:  # not an error (a host may keep e.g. the model elsewhere), but worth a look on a new machine
        warnings.warn(f"paths outside paths.data / paths.models / repo: {outside}")


def test_cfg_tool():
    import sys
    rc, out, _ = run([sys.executable, "tools/cfg.py", "--get", "paths.data"], 120)
    assert rc == 0 and out.strip(), out
