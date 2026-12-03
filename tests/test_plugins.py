"""attention plug-ins (specrq.attn.load_plugins) and the example backend examples/attn_recent.py (CPU)."""
import os

import torch

import specrq.attn as A
from specrq.tau import views as TV

EX = "examples/attn_recent.py"


def test_load_plugins_flag_env_idempotent(monkeypatch):
    monkeypatch.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    argv = ["drv.py", "--x", "1", "--attn_module", EX, "--y"]
    A.load_plugins(argv)
    assert argv == ["drv.py", "--x", "1", "--y"]  # the flag never reaches the driver's argparse
    n = len(A.PLUGINS)
    monkeypatch.setenv(A.ENV, EX)
    argv = ["drv.py", f"--attn_module={EX}"]
    A.load_plugins(argv)  # same file via env and '=' form: loaded once
    assert argv == ["drv.py"] and len(A.PLUGINS) == n
    assert any(p["file"] and p["file"].endswith(EX) and p["sha256"] for p in A.plugin_info())


def test_example_names():
    A.load_plugins(["x", "--attn_module", EX])
    assert A.lookup("recent512").__name__ == "Recent" and A.lookup("recentv512").__name__ == "Recent"
    assert A.lookup("stream512").__name__ == "Selection"  # built-ins unchanged
    s = TV.draft_specs(["recent512", "recentv512", "evict512"])
    assert s["recent512"] == s["evict512"] == {"kind": "evict", "budget": 512, "sinks": 16}
    assert s["recentv512"] == {"kind": "recent", "budget": 512, "sinks": 16}
    assert TV.VIEWS["recent"].__name__ == "RecentView"


def test_recent_view_equals_evict_view():
    """the example's own tau view reads exactly the positions of the existing evict view (synthetic layer)"""
    A.load_plugins(["x", "--attn_module", EX])
    P, N, G, Hkv, D = 700, 40, 6, 2, 8
    Tt = P + N
    g = torch.Generator().manual_seed(0)
    lc = TV.LayerCtx(f=None, l=0, P=P, N=N, Tt=Tt, G=G, Kx=torch.randn(Tt, Hkv, D, generator=g),
                     Vx=torch.randn(Tt, Hkv, D, generator=g), ipos=torch.arange(P, Tt), jall=torch.arange(Tt),
                     dev="cpu", snap={})
    spec = {"budget": 512, "sinks": 16}
    ev = TV.VIEWS["evict"]("evict512", {"kind": "evict", **spec}).reference_kv(lc, {})
    rv = TV.VIEWS["recent"]("recentv512", {"kind": "recent", **spec}).reference_kv(lc, {})

    def dense(parts):  # [N, Tt] bool: which positions each query reads (union of the parts)
        out = torch.zeros(N, Tt, dtype=torch.bool)
        for K, V, mask in parts:
            idx = [int((lc.Kx == K[j]).all(-1).all(-1).nonzero()[0]) for j in range(K.shape[0])]
            out[:, idx] |= mask(0, N)
        return out
    for m in range(1, G + 1):
        assert torch.equal(dense(ev(m)), dense(rv(m))), m
