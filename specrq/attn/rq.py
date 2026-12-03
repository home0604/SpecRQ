"""Older VQ drafts of the e2e loop (restructure step 2b; the rq / hyb kinds of the former e2e_real.Draft / Attn), on the
'p'-format 2-stage RQ codebooks (d8 K256, post-RoPE K / V, chnorm) and the lut_rag / p3 / vqmma partial kernels:
  vqpL<k>+r<R>  k-stage RQ encode of positions [16, P); draft attention = VQ over [16, qpos - R + 1) + bf16 sinks
                [0, 16) + bf16 window [qpos - R + 1, qpos] from the target cache; per round the gamma + 1 verified
                tokens are encoded (on_round).
  hyb<W>p[L<k>] SnapKV-W set (sinks + top-(W - 32) per head) and window [P - 32, qpos] bf16 from the target cache,
                every other prompt token RQ-k (compacted per (layer, seq, kv-head) code planes); no per-round encode
                (generated tokens stay in the bf16 window), = tau_eval 'hyb'.
"""
from __future__ import annotations

import torch

from . import kern as EK
from .base import D, NL, SINKS, WIN, AttentionBackend, Step, tbytes
from .select import Selection


class RQCodebook:
    """'p'-format codebook file (the former e2e_real.CB): this rank's kv-heads, fp32 / bf16 codewords, mu / sd"""

    def __init__(self, m, path):
        st = torch.load(path, map_location="cpu", weights_only=False)
        assert st["d"] == 8 and st["layout"] == "hf" and st["sizes"] == [256, 256] and st["post_rope"]
        rank = getattr(m, "rank", 0)
        h0, h1 = rank * m.hkv, (rank + 1) * m.hkv
        self.f32 = torch.stack([torch.stack([torch.stack([c[h0:h1] for c in st["cb"][l][kv]], 1)
                                             for kv in range(2)]) for l in range(NL)]).cuda().contiguous()
        self.bf = self.f32.to(torch.bfloat16).contiguous()  # [L, 2, Hkv, S, 256, 8]
        self.mu = torch.stack([torch.stack([st["mu"][l][kv][h0:h1] for kv in range(2)]) for l in range(NL)]).cuda().float().contiguous()
        self.sd = torch.stack([torch.stack([st["sd"][l][kv][h0:h1] for kv in range(2)]) for l in range(NL)]).cuda().float().contiguous()


def lut_vq(a, qkv, l, lo, hi):
    """VQ partials of layer l for step a (slots [bs, bs + 16 vs) of a.ws) over the draft's code planes"""
    d, cb = a.d, a.d.cb
    (bs, _), (vs, vch) = a.plan
    c = d.codes[l]
    EK.lut_partial(qkv, [c[0, s] for s in range(d.kst)], [c[1, s] for s in range(d.kst)],
                   [cb.bf[l, 0, :, s] for s in range(d.kst)], [cb.bf[l, 1, :, s] for s in range(d.kst)],
                   a.m.inv, a.ws, a.spt, bs, vs, vch, lo, hi, a.qpos, cb.sd[l, 0], cb.mu[l, 0],
                   cb.sd[l, 1], cb.mu[l, 1], a.st.B, a.m.hkv, d.kst)


class _VQStep(Step):
    def __init__(self, be, M, m0, plan):
        m, st = be.m, be.st
        self.m, self.st, self.M, self.m0, self.d = m, st, M, m0, be
        B, hkv = st.B, m.hkv
        dev = "cuda"
        self.qpos = torch.zeros(B, dtype=torch.int32, device=dev)
        self.blo = torch.zeros(B, dtype=torch.int32, device=dev)
        self.bhi = torch.zeros(B, dtype=torch.int32, device=dev)
        self.vhi = torch.zeros(B * hkv, dtype=torch.int32, device=dev)
        self.out = torch.empty(B * M, m.hq * D, dtype=torch.bfloat16, device=dev)
        self.plan = plan
        (bs, _), vq = plan
        self.spt = bs + (16 * vq[0] if vq else 0)
        self.ws = EK.workspace(B, hkv, m.G, M, self.spt)


class HybStep(_VQStep):
    def _prep(self):
        torch.add(self.qpos, 1, out=self.bhi)
        self.blo.copy_(self.st.Pm32)

    def attend(self, qkv, l):
        m, st, d, M = self.m, self.st, self.d, self.M
        tcl = st.tc[l]
        EK.append_kv(qkv, tcl, m.inv, self.qpos, M, m.hq)
        (bs, bch), _ = self.plan
        EK.bf_partial(qkv, tcl[0], tcl[1], m.inv, self.ws, self.spt, 0, bs, bch, self.blo, self.bhi, self.qpos,
                      M, m.G, d.idx[l], d.nidx[l])
        lut_vq(self, qkv, l, d.zero, d.ncomp[l])
        return EK.combine(self.ws, self.spt, self.out, st.B, m.hkv, m.G, M)


class RQStep(_VQStep):
    def _prep(self):
        torch.add(self.qpos, 1, out=self.bhi)
        torch.add(self.qpos, 1 - self.d.R, out=self.blo)
        self.vhi.copy_(self.blo.repeat_interleave(self.m.hkv))

    def attend(self, qkv, l):
        m, st, d, M = self.m, self.st, self.d, self.M
        tcl = st.tc[l]
        EK.append_kv(qkv, tcl, m.inv, self.qpos, M, m.hq)
        (bs, bch), _ = self.plan
        EK.bf_partial(qkv, tcl[0], tcl[1], m.inv, self.ws, self.spt, 0, bs, bch, self.blo, self.bhi, self.qpos,
                      M, m.G, d.sinks, d.nsinks)
        lut_vq(self, qkv, l, d.vlo, self.vhi)
        return EK.combine(self.ws, self.spt, self.out, st.B, m.hkv, m.G, M)


class Hybrid(Selection):
    kind = "hyb"
    n_extra = SINKS

    def __init__(self, name, m, st, cb=None):
        AttentionBackend.__init__(self, name, m, st)
        self.cb = cb
        self.stream = False
        self.W = int(name[3:].split("p")[0])
        self.kst = int(name.split("L")[-1]) if "L" in name else 2  # v6: hyb512pL1 (1-bit VQ part)

    @classmethod
    def matches(cls, name):
        return name.startswith("hyb")

    def _alloc(self, B, hkv, Pl, dev):
        super()._alloc(B, hkv, Pl, dev)
        Tc = max(Pl) - WIN
        self.codes = torch.zeros(NL, 2, 2, B, hkv, Tc, 16, dtype=torch.uint8, device=dev)
        self.ncomp = torch.zeros(NL, B * hkv, dtype=torch.int32, device=dev)
        self.src = torch.zeros(B, hkv, Tc, dtype=torch.int32, device=dev)
        self.Tc = Tc

    def _keep(self, l, b, P, top):  # kept = sinks + top-480 (ascending) first, complement (ascending) after: stable sorts
        hkv, dev = self.m.hkv, "cuda"
        keep = torch.zeros(hkv, P - WIN, dtype=torch.int32, device=dev)
        keep.scatter_(1, top, 1)
        keep[:, :SINKS] = 1
        n_keep = keep.sum(1)
        kfirst = torch.sort(1 - keep, dim=-1, stable=True).indices
        cfirst = torch.sort(keep, dim=-1, stable=True).indices
        nm = self.idx.shape[-1]
        self.idx[l, b] = kfirst[:, :nm].int()
        self.src[b, :, :P - WIN] = cfirst.int()
        self.nidx[l, b * hkv:(b + 1) * hkv] = n_keep.int()
        self.ncomp[l, b * hkv:(b + 1) * hkv] = ((P - WIN) - n_keep).int()

    def _after_layer(self, tc, l):
        EK.rq_encode(tc[l], self.codes[l], self.cb.f32[l], self.cb.mu[l], self.cb.sd[l], self.ncomp[l], self.Tc,
                     src=self.src)

    def step(self, M, m0=0, plan=None):
        return HybStep(self, M, m0, plan)

    def nv_max(self, st):
        return self.idx.shape[-1] + WIN + st.gen + 16, self.Tc

    def describe(self):
        return {"name": self.name, "kind": self.kind,
                "window": "0 (selected tokens / window read from the target bf16 cache)"}

    @classmethod
    def reference_kv(cls, name):
        """hyb<W>p[L<k>] -> tau hyb<W>pL<k> (k default 2; tau's 'p' = the greedy 'p'-format file of specrq.tau.views.CB,
        the e2e driver's codebook comes from its --cb option)"""
        W = int(name[3:].split("p")[0])
        return f"hyb{W}pL{int(name.split('L')[-1]) if 'L' in name else 2}"


class RQDraft(AttentionBackend):
    kind = "rq"

    def __init__(self, name, m, st, cb=None):
        super().__init__(name, m, st)
        self.cb = cb
        self.stream = False
        self.kst, self.R = int(name[4]), int(name.split("+r")[1])

    @classmethod
    def matches(cls, name):
        return name.startswith("vqpL")

    @torch.no_grad()
    def build(self, tc, qlast):
        """positions [16, P) encoded in place (planes indexed by position)"""
        m, st, B, hkv = self.m, self.st, self.st.B, self.m.hkv
        Pl = st.P_list
        dev = "cuda"
        if not hasattr(self, "codes"):
            self.codes = torch.zeros(NL, 2, self.kst, B, hkv, st.T, 16, dtype=torch.uint8, device=dev)
            self.sinks = torch.arange(SINKS, device=dev, dtype=torch.int32)[None, None].expand(B, hkv, SINKS).contiguous()
            self.nsinks = torch.full((B * hkv,), SINKS, device=dev, dtype=torch.int32)
            self.vlo = torch.full((B * hkv,), SINKS, device=dev, dtype=torch.int32)
        lo = torch.full((B,), SINKS, device=dev, dtype=torch.int32)
        cnt = (torch.tensor(Pl, device=dev, dtype=torch.int32) - SINKS).repeat_interleave(hkv).contiguous()
        for l in range(NL):
            EK.rq_encode(tc[l], self.codes[l], self.cb.f32[l], self.cb.mu[l], self.cb.sd[l], cnt,
                         max(Pl) - SINKS, lo=lo)

    def on_round(self, st, gamma):
        """encode graph body: the gamma + 1 positions verified this round, [old_len, old_len + gamma + 1)"""
        G1 = gamma + 1
        enc_cnt = torch.full((st.B * self.m.hkv,), G1, dtype=torch.int32, device="cuda")

        def enc_fn():
            for l in range(NL):
                EK.rq_encode(st.tc[l], self.codes[l], self.cb.f32[l], self.cb.mu[l], self.cb.sd[l], enc_cnt, G1,
                             lo=st.old_len)
        return enc_fn

    def free(self):
        for k in ("idx", "nidx", "codes", "ncomp", "src", "sinks", "nsinks", "vlo", "zero"):
            if hasattr(self, k):
                delattr(self, k)

    def step(self, M, m0=0, plan=None):
        return RQStep(self, M, m0, plan)

    def nv_max(self, st):
        return SINKS + self.R + 8, st.T

    def memory_bytes(self):
        return {"codes": tbytes(self.codes), "codebooks": tbytes(self.cb.f32, self.cb.bf, self.cb.mu, self.cb.sd)}

    def describe(self):
        return {"name": self.name, "kind": self.kind, "window": "0 (sinks / window read from the target bf16 cache)"}

    @classmethod
    def reference_kv(cls, name):
        """vqpL<k>+r<R> -> the same tau name (format 'p' = the greedy 'p'-format file of specrq.tau.views.CB; the e2e
        driver's codebook comes from its --cb option): VQ for positions <= i - R, bf16 sinks and window in both"""
        return name
