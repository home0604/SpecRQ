"""snapkvc<W> (compacted SnapKV, specrq/attn/select.py CompactSelection) vs snapkv<W> on synthetic data (no model):
the same selected set; the compacted buffer holds exactly the gathered target-cache rows; the draft attention step on the
compacted buffer is bit-equal to the index-list step at the same plan, over a few simulated rounds (draft writes, target
verify rows copied by on_round). Select with `pytest -m gpu tests/test_snapkvc.py` (CUDA_VISIBLE_DEVICES=<id>)."""
import types

import pytest

from conftest import need_gpu


@pytest.mark.gpu
def test_snapkvc_matches_snapkv():
    need_gpu()
    import torch
    from specrq.attn import kern as EK
    from specrq.attn import make
    from specrq.attn.base import D, NL, WIN
    from specrq.kvq.kernels import inv_freq_llama
    torch.manual_seed(0)
    dev = "cuda"
    hkv, G, B, W, gen, gmax = 8, 4, 2, 512, 32, 3
    P_list = [1500, 1201]
    T = -(-(max(P_list) + gen + 2 * gmax + 2) // 64) * 64
    m = types.SimpleNamespace(hkv=hkv, G=G, hq=hkv * G, inv=inv_freq_llama(D, device=dev))
    st = types.SimpleNamespace(B=B, T=T, gen=gen, cap=gen + gmax + 2, P_list=P_list,
                               tc=(torch.randn(NL, 2, B, hkv, T, D, device=dev) * 0.5).to(torch.bfloat16))
    st.P = torch.tensor(P_list, dtype=torch.int32, device=dev)
    st.Pm32 = st.P - WIN
    st.length = st.P.clone()
    st.old_len = st.P.clone()
    qlast = [[(torch.randn(WIN, hkv * G, D, device=dev)).to(torch.bfloat16) for _ in range(B)] for _ in range(NL)]
    g = make(f"snapkv{W}", m, st)
    c = make(f"snapkvc{W}", m, st)
    assert type(c).__name__ == "CompactSelection" and type(g).__name__ == "Selection"
    g.build(st.tc, qlast)
    c.build(st.tc, qlast)
    assert torch.equal(g.idx, c.idx) and torch.equal(g.nidx, c.nidx)
    for b, P in enumerate(P_list):
        n = c.nsel_b[b]
        assert n == min(W - WIN, P - WIN) and int(c.coff[b]) == n - (P - WIN)
        for l in (0, NL - 1):
            ref = st.tc[l, :, b][:, torch.arange(hkv)[:, None], g.idx[l, b, :, :n].long()]
            assert torch.equal(c.ckv[l, :, b, :, :n], ref)
            assert torch.equal(c.ckv[l, :, b, :, n:n + WIN], st.tc[l, :, b, :, P - WIN:P])
    plan = ((4, 256), None)
    tc0 = st.tc.clone()
    enc = c.on_round(st, gmax)
    for rnd in range(3):
        for j in range(gmax):  # draft steps: gather (writes the target cache) vs compacted (writes ckv), same qkv
            sg, sc = g.step(1, j, plan), c.step(1, j, plan)
            qkv = (torch.randn(B, (m.hq + 2 * hkv) * D, device=dev) * 0.5).to(torch.bfloat16)
            sg.prep(st.length)
            sc.prep(st.length)
            for l in (0, 7, NL - 1):
                og, oc = sg(qkv, l).clone(), sc(qkv, l).clone()
                assert torch.equal(og, oc), (rnd, j, l, (og.float() - oc.float()).abs().max().item())
        # verify: target K / V of gamma + 1 rows written into the target cache (random here), then accept a, copy
        st.old_len.copy_(st.length)
        for b in range(B):
            L0 = int(st.length[b])
            st.tc[:, :, b, :, L0:L0 + gmax + 1] = (torch.randn_like(st.tc[:, :, b, :, L0:L0 + gmax + 1].float()) *
                                                   0.5).to(torch.bfloat16)
        acc = torch.tensor([rnd % (gmax + 1), (rnd + 1) % (gmax + 1)], dtype=torch.int32, device=dev)
        st.length.add_(acc + 1)
        enc()
        for b in range(B):
            L1, n, P = int(st.length[b]), c.nsel_b[b], P_list[b]
            assert torch.equal(c.ckv[:, :, b, :, n:n + WIN + L1 - P], st.tc[:, :, b, :, P - WIN:L1])
    assert c.memory_bytes()["compact_kv"] > 0 and torch.equal(st.tc[..., :max(P_list) - WIN, :][:, :, :, :, :1000],
                                                               tc0[..., :max(P_list) - WIN, :][:, :, :, :, :1000])
