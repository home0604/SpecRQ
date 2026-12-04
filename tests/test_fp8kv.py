"""fp8kv[s1][+r<R>] (specrq/attn/fp8kv.py) and w4full (specrq/attn/full.py) on synthetic data (no model):
  1. the Triton e4m3 encoder (q8_rows / append8) is bit-equal to torch's float8_e4m3fn cast of the clamped value
     (random magnitudes over the whole e4m3 range incl. subnormals, ties and saturation);
  2. build / on_round: the e4m3 copy equals torch's cast of the target-cache rows with the calibrated (or 1.0) scales;
  3. the draft attention step (ours) vs an fp32 reference on the dequantised KV (+ bf16 sinks / window for +r<R>) over a
     few simulated rounds (draft writes, verify rows, on_round copy);
  4. the FlashInfer fp8 path (experiments/39_fi_e2e Handler, page 64, kv e4m3) vs the same reference (skipped without
     FlashInfer);
  5. w4full: registry / tau view / fi_capable.
Select with `pytest -m gpu tests/test_fp8kv.py` (CUDA_VISIBLE_DEVICES=<id>)."""
import math
import sys
import types
from pathlib import Path

import pytest

from conftest import need_gpu

REPO = Path(__file__).resolve().parents[1]


def _setup(B=2, P_list=(1500, 1201), gen=32, gmax=4, seed=0):
    import torch
    from specrq.attn.base import D, NL
    from specrq.kvq.kernels import inv_freq_llama
    torch.manual_seed(seed)
    dev = "cuda"
    hkv, G = 8, 4
    T = -(-(max(P_list) + gen + 2 * gmax + 2) // 64) * 64
    m = types.SimpleNamespace(hkv=hkv, G=G, hq=hkv * G, inv=inv_freq_llama(D, device=dev))
    # per-channel magnitudes over ~4 decades (as post-RoPE K / V), a few outlier channels
    mag = torch.exp(torch.empty(NL, 2, 1, hkv, 1, D, device=dev).uniform_(-4, 1.5))
    st = types.SimpleNamespace(B=B, T=T, gen=gen, cap=gen + gmax + 2, P_list=list(P_list), Pmax=max(P_list),
                               tc=(torch.randn(NL, 2, B, hkv, T, D, device=dev) * mag).to(torch.bfloat16))
    st.P = torch.tensor(P_list, dtype=torch.int32, device=dev)
    st.length = st.P.clone()
    st.old_len = st.P.clone()
    return m, st


def _torch_e4m3(x, sc):
    import torch
    return (x.float() / sc).clamp(-448, 448).to(torch.float8_e4m3fn).view(torch.uint8)


@pytest.mark.gpu
def test_e4m3_encoder_bit_equal():
    need_gpu()
    import torch
    from specrq.attn import fp8kv as F8
    dev = "cuda"
    n = 1 << 16
    e = torch.empty(n, device=dev).uniform_(-14, 10)
    x = torch.sign(torch.randn(n, device=dev)) * torch.exp2(e)
    # edges: subnormal grid points / midpoints, the normal boundary 2^-6, ties at 3 mantissa bits, saturation
    sub = torch.arange(0, 17, device=dev) * 2.0 ** -10
    ties = (torch.arange(8, 16, device=dev) + 0.5) * 2.0 ** torch.arange(-9, 6, device=dev)[:, None] / 8
    big = torch.tensor([440., 448., 450., 464., 480., 1e4, -1e4, 0.0, -0.0, 2 ** -6, 2 ** -6 * 0.999, 2 ** -10,
                        2 ** -11, 3 * 2 ** -11], device=dev)
    x = torch.cat([x, sub, -sub, ties.flatten(), -ties.flatten(), big]).to(torch.bfloat16)
    N = x.numel()
    Tt = -(-N // 128)
    src = torch.zeros(1, 2, 1, 1, Tt * 2, 128, dtype=torch.bfloat16, device=dev)
    src.view(-1)[:N] = x
    for scale in (1.0, 0.37):
        sc = torch.full((1, 2, 1, 1, 128), scale, device=dev)
        dst = torch.zeros(src.shape, dtype=torch.uint8, device=dev)
        lo = torch.zeros(1, dtype=torch.int32, device=dev)
        cnt = torch.tensor([Tt * 2], dtype=torch.int32, device=dev)
        F8.q8_rows(src, dst, sc, lo, cnt, Tt * 2)
        ref = _torch_e4m3(src, scale)
        bad = (dst != ref).sum().item()
        assert bad == 0, (scale, bad, src.view(-1)[(dst != ref).view(-1)][:8].tolist())


def _ref_step(m, st, d, qkv, qpos, l):
    """fp32 attention of one draft step (M = 1) over what the draft reads: e4m3 rows (dequantised) and, for R > 0, the
    bf16 sinks / window of the target cache"""
    import torch
    from specrq.attn.base import D, SINKS
    B, hkv, G = st.B, m.hkv, m.G
    out = torch.empty(B, m.hq * D, device="cuda")
    for b in range(B):
        qp = int(qpos[b])
        x = qkv[b].float()
        q = x[:m.hq * D].view(m.hq, D)
        ang = qp * m.inv.float()
        cos, sin = torch.cos(torch.cat([ang, ang])), torch.sin(torch.cat([ang, ang]))
        qr = q * cos + torch.cat([-q[:, D // 2:], q[:, :D // 2]], -1) * sin
        k8 = d.buf[l, 0, b, :, :qp + 1].view(torch.float8_e4m3fn).float() * d.sc[l, 0, b][:, None]
        v8 = d.buf[l, 1, b, :, :qp + 1].view(torch.float8_e4m3fn).float() * d.sc[l, 1, b][:, None]
        if d.R:
            w0 = max(SINKS, qp + 1 - d.R)
            for X, kv in ((k8, 0), (v8, 1)):
                X[:, :SINKS] = st.tc[l, kv, b, :, :SINKS].float()
                X[:, w0:qp + 1] = st.tc[l, kv, b, :, w0:qp + 1].float()
        s = torch.einsum("hgd,htd->hgt", qr.view(hkv, G, D), k8) / math.sqrt(D)
        o = torch.einsum("hgt,htd->hgd", s.softmax(-1), v8)
        out[b] = o.reshape(-1)
    return out


def _rounds(name, use_fi=False, rounds=3, gmax=4):
    import torch
    from specrq.attn import make
    from specrq.attn.base import D
    m, st = _setup(gmax=gmax)
    d = make(name, m, st)
    assert type(d).__name__ == "Fp8KV"
    d.build(st.tc, None)
    B, hkv = st.B, m.hkv
    # build: e4m3 copy of [0, P_b) = torch's cast with the scales; calibrated scales = absmax / 448
    for b, P in enumerate(st.P_list):
        if d.scale == "cal":
            am = st.tc[:, :, b, :, :P].float().abs().amax(3)
            assert torch.allclose(d.sc[:, :, b], (am / 448).clamp(min=2.0 ** -30))
        else:
            assert bool((d.sc == 1).all())
        ref = _torch_e4m3(st.tc[:, :, b, :, :P], d.sc[:, :, b][:, :, :, None, :])
        assert torch.equal(d.buf[:, :, b, :, :P], ref)
    enc = d.on_round(st, gmax)
    errs = []
    E = None
    if use_fi:
        sys.path.insert(0, str(REPO / "experiments" / "39_fi_e2e"))
        import fi_e2e
        from specrq.specdec import loop as E
        plan = fi_e2e.FI_PLAN
    else:
        plan = ((5, 512), ((1, 256) if d.R else None))
    for rnd in range(rounds):
        steps = [d.step(1, j, plan) for j in range(gmax)]
        if use_fi:
            for j, a in enumerate(steps):
                a.fi = fi_e2e.Handler(E, a)
                a.fi.plan([int(x) + j for x in st.length.tolist()])
        for j in range(gmax):
            a = steps[j]
            qkv = (torch.randn(B, (m.hq + 2 * hkv) * D, device="cuda") * 2).to(torch.bfloat16)
            a.prep(st.length)
            for l in (0, 13, 31):
                o = a(qkv, l).float()
                r = _ref_step(m, st, d, qkv, a.qpos, l)
                errs.append(((o - r).norm() / r.norm()).item())
                if not d.R:  # the step wrote its own K / V as e4m3 at qpos (= torch's cast of the bf16-rounded RoPE'd K)
                    for b in range(B):
                        qp = int(a.qpos[b])
                        vv = qkv[b, (m.hq + hkv) * D:].view(hkv, D)
                        assert torch.equal(d.buf[l, 1, b, :, qp], _torch_e4m3(vv, d.sc[l, 1, b]))
        # verify rows of the target cache (random), accept, on_round copy
        st.old_len.copy_(st.length)
        for b in range(B):
            L0 = int(st.length[b])
            st.tc[:, :, b, :, L0:L0 + gmax + 1] = (torch.randn_like(st.tc[:, :, b, :, L0:L0 + gmax + 1].float())
                                                   ).to(torch.bfloat16)
        acc = torch.tensor([rnd % (gmax + 1), (rnd + 2) % (gmax + 1)], dtype=torch.int32, device="cuda")
        st.length.add_(acc + 1)
        enc()
        for b in range(B):
            L0 = int(st.old_len[b])
            ref = _torch_e4m3(st.tc[:, :, b, :, L0:L0 + gmax + 1], d.sc[:, :, b][:, :, :, None, :])
            assert torch.equal(d.buf[:, :, b, :, L0:L0 + gmax + 1], ref)
    mem = d.memory_bytes()
    assert mem["fp8_kv"] == st.tc.numel()
    return max(errs), d


@pytest.mark.gpu
@pytest.mark.parametrize("name", ["fp8kv", "fp8kvs1", "fp8kv+r128"])
def test_fp8kv_ours_vs_reference(name):
    need_gpu()
    err, _ = _rounds(name)
    assert err < 6e-3, (name, err)


@pytest.mark.gpu
@pytest.mark.parametrize("name", ["fp8kv", "fp8kvs1"])
def test_fp8kv_flashinfer_vs_reference(name):
    need_gpu()
    try:
        sys.path.insert(0, str(REPO / "experiments" / "39_fi_e2e"))
        import fi_e2e  # noqa: F401
    except Exception as e:  # noqa: BLE001
        pytest.skip(f"FlashInfer path not importable: {e}")
    err, _ = _rounds(name, use_fi=True)
    assert err < 1e-2, (name, err)


def test_w4full_and_views():
    from specrq.attn import lookup
    from specrq.attn.full import FullAttention, W4Full
    from specrq.attn.fp8kv import Fp8KV
    from specrq.tau import views as TV
    assert lookup("w4full") is W4Full and lookup("ar") is FullAttention and lookup("fp8kv+r128") is Fp8KV
    assert W4Full.fi_capable and W4Full.reference_kv("w4full") == "exact"
    assert TV.draft_specs(["w4full"])["w4full"] == {"kind": "exact"}
    s = TV.draft_specs(["fp8kv@w4"] if "w4" in TV.wsrc.SOURCES else ["fp8kv"])
    assert list(s.values())[0]["kind"] == "fp8kv"
    assert TV.draft_specs(["fp8kvs1+r128"])["fp8kvs1+r128"] == {"kind": "fp8kv", "scale": "one", "R": 128}
