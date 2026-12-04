"""kvq<b>[g<G>][+r<R>] (specrq/attn/kvq.py) on synthetic data (no model):
  1. build: codes / scales / zeros of every complete prompt group = kivi_fake's quantisation (specrq/tau/quant.py, post-RoPE
     K per channel over G tokens, V per token over G channels) of the bf16 cache values: codes bit-equal to the torch
     computation, dequantised values within fp16 rounding of kivi_fake's reconstruction;
  2. draft attention (ours) vs an fp32 reference on the dequantised codes + bf16 sinks / window over a few simulated
     rounds; on_round codes exactly the groups completed by the accepted tokens (cend);
  3. tau view: kvq4g32+r128 -> kivi spec with post True.
Select with `pytest -m gpu tests/test_kvq.py` (CUDA_VISIBLE_DEVICES=<id>)."""
import math
import types

import pytest

from conftest import need_gpu


def _setup(B=2, P_list=(1500, 1201), gen=64, gmax=4, seed=0):
    import torch
    from specrq.attn.base import D, NL
    from specrq.kvq.kernels import inv_freq_llama
    torch.manual_seed(seed)
    dev = "cuda"
    hkv, G = 8, 4
    T = -(-(max(P_list) + gen + 2 * gmax + 2) // 64) * 64
    m = types.SimpleNamespace(hkv=hkv, G=G, hq=hkv * G, inv=inv_freq_llama(D, device=dev))
    mag = torch.exp(torch.empty(NL, 2, 1, hkv, 1, D, device=dev).uniform_(-3, 1.5))
    st = types.SimpleNamespace(B=B, T=T, gen=gen, cap=gen + gmax + 2, P_list=list(P_list), Pmax=max(P_list),
                               tc=(torch.randn(NL, 2, B, hkv, T, D, device=dev) * mag).to(torch.bfloat16))
    st.P = torch.tensor(P_list, dtype=torch.int32, device=dev)
    st.length = st.P.clone()
    st.old_len = st.P.clone()
    return m, st


def _ref_codes(x, bits, kv, G):
    """torch codes / scale / zero of kivi_fake (fp32) for x [T, H, D] (T a multiple of G for K)"""
    import torch
    L = 2 ** bits - 1
    if kv == 0:
        g = x.view(-1, G, *x.shape[1:])
        lo, hi = g.amin(1, keepdim=True), g.amax(1, keepdim=True)
    else:
        g = x.unflatten(-1, (x.shape[-1] // G, G))
        lo, hi = g.amin(-1, keepdim=True), g.amax(-1, keepdim=True)
    s = ((hi - lo) / L).clamp(min=1e-6)
    q = torch.round((g - lo) / s).clamp(0, L)
    return q, s, lo


def _deq(d, l, b, n):
    """dequantised K / V [Hkv, n, D] (fp32) of positions [0, n) from the packed codes"""
    import torch
    per = 8 // d.bits
    sh = torch.arange(per, device="cuda") * d.bits
    out = []
    for c, sc, z, kv in ((d.kc, d.ks, d.kz, 0), (d.vc, d.vs, d.vz, 1)):
        by = c[l, b, :, :n].long()  # [H, n, DB]
        q = ((by[..., None, :] >> sh[:, None]) & (2 ** d.bits - 1)).flatten(-2).float()  # [H, n, D], planar
        if kv == 0:
            s = sc[l, b][:, torch.arange(n, device="cuda") // d.G].float()
            zz = z[l, b][:, torch.arange(n, device="cuda") // d.G].float()
        else:
            s = sc[l, b, :, :n].float().repeat_interleave(d.G, -1)
            zz = z[l, b, :, :n].float().repeat_interleave(d.G, -1)
        out.append((q.half() * s.half() + zz.half()).float())
    return out


def _ref_step(m, st, d, qkv, qpos, l):
    import torch
    from specrq.attn.base import D, SINKS
    B, hkv, G = st.B, m.hkv, m.G
    out = torch.empty(B, m.hq * D, device="cuda")
    for b in range(B):
        qp = int(qpos[b])
        q = qkv[b].float()[:m.hq * D].view(m.hq, D)
        ang = qp * m.inv.float()
        cos, sin = torch.cos(torch.cat([ang, ang])), torch.sin(torch.cat([ang, ang]))
        qr = q * cos + torch.cat([-q[:, D // 2:], q[:, :D // 2]], -1) * sin
        qend = max(SINKS, min(qp + 1 - d.R, int(d.cend[b])))
        K = st.tc[l, 0, b, :, :qp + 1].float().clone()
        V = st.tc[l, 1, b, :, :qp + 1].float().clone()
        kd, vd = _deq(d, l, b, qend)
        K[:, SINKS:qend], V[:, SINKS:qend] = kd[:, SINKS:qend], vd[:, SINKS:qend]
        s = torch.einsum("hgd,htd->hgt", qr.view(hkv, G, D), K) / math.sqrt(D)
        out[b] = torch.einsum("hgt,htd->hgd", s.softmax(-1), V).reshape(-1)
    return out


def _check_codes(d, st, b, g0, g1):
    """groups [g0, g1) of seq b, all layers: codes bit-equal to the torch kivi computation, scales fp16 of it"""
    import torch
    from specrq.attn.base import NL
    G = d.G
    per = 8 // d.bits
    sh = torch.arange(per, device="cuda") * d.bits
    for l in (0, NL - 1):
        for kv, c in ((0, d.kc), (1, d.vc)):
            x = st.tc[l, kv, b, :, g0 * G:g1 * G].float().transpose(0, 1)  # [n, H, D]
            q, s, lo = _ref_codes(x, d.bits, kv, G)
            q = q.reshape(x.shape)
            got = ((c[l, b, :, g0 * G:g1 * G].long()[..., None, :] >> sh[:, None]) & (2 ** d.bits - 1)).flatten(-2)
            assert torch.equal(got.float(), q.transpose(0, 1)), (l, kv, (got.float() != q.transpose(0, 1)).sum().item())
            if kv == 0:
                assert torch.equal(d.ks[l, b, :, g0:g1], s[:, 0].transpose(0, 1).half())
                assert torch.equal(d.kz[l, b, :, g0:g1], lo[:, 0].transpose(0, 1).half())
            else:
                assert torch.equal(d.vs[l, b, :, g0 * G:g1 * G], s[..., 0].transpose(0, 1).half())


def _rounds(name, rounds=4, gmax=4):
    import torch
    from specrq.attn import make
    from specrq.attn.base import D
    m, st = _setup(gmax=gmax)
    d = make(name, m, st)
    assert type(d).__name__ == "KVQ"
    d.build(st.tc, None)
    G = d.G
    for b, P in enumerate(st.P_list):
        assert int(d.cend[b]) == P // G * G
        _check_codes(d, st, b, 0, P // G)
    enc = d.on_round(st, gmax)
    plan = ((5, 512), (1, 256))
    errs = []
    B, hkv = st.B, m.hkv
    for rnd in range(rounds):
        steps = [d.step(1, j, plan) for j in range(gmax)]
        for j in range(gmax):
            a = steps[j]
            qkv = (torch.randn(B, (m.hq + 2 * hkv) * D, device="cuda") * 2).to(torch.bfloat16)
            a.prep(st.length)
            for l in (0, 13, 31):
                o = a(qkv, l).float()
                r = _ref_step(m, st, d, qkv, a.qpos, l)
                errs.append(((o - r).norm() / r.norm()).item())
        st.old_len.copy_(st.length)
        for b in range(B):
            L0 = int(st.length[b])
            st.tc[:, :, b, :, L0:L0 + gmax + 1] = (torch.randn_like(st.tc[:, :, b, :, L0:L0 + gmax + 1].float())
                                                   ).to(torch.bfloat16)
        acc = torch.tensor([gmax, (rnd + 2) % (gmax + 1)], dtype=torch.int32, device="cuda")
        c0 = d.cend.clone()
        st.length.add_(acc + 1)
        enc()
        for b in range(B):
            Ln = int(st.length[b])
            assert int(d.cend[b]) == Ln // G * G
            if int(d.cend[b]) > int(c0[b]):
                _check_codes(d, st, b, int(c0[b]) // G, Ln // G)
    d.on_reset()
    assert torch.equal(d.cend, d.cend0)
    return max(errs), d


@pytest.mark.gpu
@pytest.mark.parametrize("name", ["kvq4g32+r128", "kvq2g32+r128", "kvq2g128+r128", "kvq4g64+r128", "kvq4g32"])
def test_kvq_vs_reference(name):
    need_gpu()
    err, d = _rounds(name)
    assert err < 6e-3, (name, err)


def test_kvq_tau_view():
    from specrq.attn import lookup
    from specrq.attn.kvq import KVQ
    from specrq.tau import views as TV
    assert lookup("kvq4g32+r128") is KVQ and lookup("kvq2+r128") is KVQ
    s = TV.draft_specs(["kvq4g32+r128"])["kvq4g32+r128"]
    assert s == {"kind": "kivi", "bits": 4, "group": 32, "R": 128, "post": True}
    v = TV.views_for({"x": s}, {})["x"]
    assert v.post is True and v.group == ("kivi", 4, 32, True)
    v0 = TV.views_for({"y": TV.draft_specs(["kivi4g32+r128"])["kivi4g32+r128"]}, {})["y"]
    assert v0.post is TV.OPTS["kivi_post"]
