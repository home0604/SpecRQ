"""Token-selection drafts over the target bf16 cache (restructure step 2b; the snapkv / stream kinds of the former
e2e_real.Draft / Attn):
  snapkv<W>  SnapKV selection (last 32 prompt queries, softmax, pool 5, sum over the group; = tau_eval snap_select)
             -> index list of W - 32 positions per (layer, seq, kv-head); the draft reads those positions + the window
             [P - 32, qpos] straight from the target cache (no copy).
  stream<W>  StreamingLLM-W (MagicDec): 16 sinks + the last W - 16 prompt tokens, then the growing window.
  snapkvc<W> (opt-in, 2026-12-04) SnapKV-W with the same selection, COMPACTED: at build ("compress") the selected
             positions (sorted, per (layer, seq, kv-head)) and the window [P - 32, P) are copied into a contiguous bf16
             buffer ckv [NL, 2, B, Hkv, Tc, D]; row j of seq b holds token position j - coff[b] for j >= nsel_b
             (coff[b] = nsel_b - (P_b - 32)). Each draft step writes its own K / V at row qpos + coff (RoPE at qpos)
             and reads rows [0, qpos + coff] as one contiguous range (no index list); per round the target K / V of the
             gamma + 1 verified positions are copied from the target cache into the buffer (on_round, timed as
             'encode'), so the draft reads the same values in the same order as snapkv<W> (only the layout differs).
             The FlashInfer path (--bf16_attn) reads it with page 64 like the AR step.
Both have kind 'snapkv' (the FlashInfer path keys on it). The hybrid draft (hyb..) extends Selection in rq.py.
tau views (reference_kv): snapkv<W> = snapkvc<W> = tau snapkv<W>; stream<W> -> tau evict<W>, whose window slides (16
sinks + the last W - 16 positions before each query) where stream<W> keeps [P - W + 16, P) and appends the generated
tokens.
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from . import kern as EK
from .base import D, NL, SINKS, WIN, AttentionBackend, Step, tbytes


@torch.no_grad()
def snap_scores(m, tc, qlast, l, b, P):
    """tau_eval.snap_select on the cached (post-RoPE) keys: [Hkv, P - WIN] pooled window attention."""
    q = qlast[l][b].float() / math.sqrt(D)  # [WIN, hq, D]
    k = tc[l, 0, b, :, :P].float()  # [hkv, P, D]
    sc = torch.einsum("wkgd,ktd->kgwt", q.view(WIN, m.hkv, m.G, D), k).reshape(m.hq, WIN, P)
    jj = torch.arange(P, device="cuda")
    sc.masked_fill_(jj[None, None, :] > (P - WIN + torch.arange(WIN, device="cuda"))[None, :, None], float("-inf"))
    a = sc.softmax(-1)[..., :P - WIN].sum(1)
    a = F.avg_pool1d(a[:, None], kernel_size=5, padding=2, stride=1)[:, 0]
    return a.view(m.hkv, m.G, -1).sum(1)


class SelStep(Step):
    """draft step: selected positions idx[l] (nidx[l] per (b, kv-head)) + the bf16 window [P - 32, qpos]"""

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
        self.plan = plan  # ((bf_splits, bf_chunk), (vq_splits, vq_chunk) or None)
        (bs, _), vq = plan
        self.spt = bs + (16 * vq[0] if vq else 0)
        self.ws = EK.workspace(B, hkv, m.G, M, self.spt)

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
        return EK.combine(self.ws, self.spt, self.out, st.B, m.hkv, m.G, M)


class Selection(AttentionBackend):
    kind = "snapkv"
    n_extra = 0  # extra index-list slots (hyb: the 16 sinks)

    def __init__(self, name, m, st, cb=None):
        super().__init__(name, m, st)
        self.cb = cb
        self.stream = name.startswith("stream")
        self.W = int(name[6:])

    @classmethod
    def matches(cls, name):
        return (name.startswith("snapkv") and name[6:].isdigit()) or name.startswith("stream")

    def _alloc(self, B, hkv, Pl, dev):
        nmax = self.W - WIN + self.n_extra
        self.idx = torch.zeros(NL, B, hkv, nmax, dtype=torch.int32, device=dev)
        self.nidx = torch.zeros(NL, B * hkv, dtype=torch.int32, device=dev)

    def _keep(self, l, b, P, top):
        self.idx[l, b, :, :top.shape[1]] = top.sort(-1).values.int()
        self.nidx[l, b * self.m.hkv:(b + 1) * self.m.hkv] = top.shape[1]

    def _after_layer(self, tc, l):
        pass

    @torch.no_grad()
    def build(self, tc, qlast):
        """selection from the target cache (all layers); allocates on first call, rewrites in place after."""
        m, st, B, hkv = self.m, self.st, self.st.B, self.m.hkv
        Pl = st.P_list
        dev = "cuda"
        nsel = self.W - WIN
        if not hasattr(self, "idx"):
            self._alloc(B, hkv, Pl, dev)
        for l in range(NL):
            for b in range(B):
                P = Pl[b]
                if self.stream:  # fixed positions [0, 16) + [P - W + 16, P - 32) (+ window [P - 32, qpos] in attn)
                    pos = torch.cat([torch.arange(SINKS, device=dev), torch.arange(P - self.W + SINKS, P - WIN, device=dev)])
                    self.idx[l, b, :, :pos.numel()] = pos.int()[None]
                    self.nidx[l, b * hkv:(b + 1) * hkv] = pos.numel()
                    continue
                top = snap_scores(m, tc, qlast, l, b, P).topk(min(nsel, P - WIN), -1).indices
                self._keep(l, b, P, top)
            self._after_layer(tc, l)
        self.zero = torch.zeros(B * hkv, dtype=torch.int32, device=dev)

    def free(self):
        for k in ("idx", "nidx", "codes", "ncomp", "src", "sinks", "nsinks", "vlo", "zero"):
            if hasattr(self, k):
                delattr(self, k)

    def step(self, M, m0=0, plan=None):
        return SelStep(self, M, m0, plan)

    def nv_max(self, st):
        return self.W - WIN + WIN + st.gen + 16, 0

    def memory_bytes(self):
        return {"idx": tbytes(getattr(self, "idx", None), getattr(self, "nidx", None)),
                "vq_codes": tbytes(getattr(self, "codes", None), getattr(self, "ncomp", None), getattr(self, "src", None))}

    def describe(self):
        return {"name": self.name, "kind": self.kind,
                "window": "0 (selected tokens / window read from the target bf16 cache)"}

    @classmethod
    def reference_kv(cls, name):
        """snapkv<W> -> tau snapkv<W> (same set and window); stream<W> -> tau evict<W>: tau slides the window (16 sinks +
        the last W - 16 positions before each query), this backend keeps [P - W + 16, P) and appends every generated token"""
        return name if name.startswith("snapkv") else "evict" + name[6:]


class CSelStep(Step):
    """draft step of snapkvc<W>: rows [0, qpos + coff] of the compacted buffer (selected tokens, window, generated)"""

    def __init__(self, be, M, m0, plan):
        m, st = be.m, be.st
        self.m, self.st, self.M, self.m0, self.d = m, st, M, m0, be
        B, hkv = st.B, m.hkv
        dev = "cuda"
        self.qpos = torch.zeros(B, dtype=torch.int32, device=dev)
        self.dst = torch.zeros(B, dtype=torch.int32, device=dev)  # compacted row of qpos
        self.blo = torch.zeros(B, dtype=torch.int32, device=dev)
        self.bhi = torch.zeros(B, dtype=torch.int32, device=dev)
        self.vhi = torch.zeros(B * hkv, dtype=torch.int32, device=dev)
        self.out = torch.empty(B * M, m.hq * D, dtype=torch.bfloat16, device=dev)
        self.plan = plan
        (bs, _), vq = plan
        self.spt = bs + (16 * vq[0] if vq else 0)
        self.ws = EK.workspace(B, hkv, m.G, M, self.spt)

    def _prep(self):
        torch.add(self.qpos, self.d.coff, out=self.dst)
        torch.add(self.dst, 1, out=self.bhi)

    def attend(self, qkv, l):
        m, st, d, M = self.m, self.st, self.d, self.M
        ckv = d.ckv[l]
        EK.append_kv_at(qkv, ckv, m.inv, self.qpos, self.dst, M, m.hq)
        (bs, bch), _ = self.plan
        # the causal mask of _bf_partial compares rows with qpos: every row read is <= qpos + coff <= qpos (nsel_b <= P_b - 32)
        EK.bf_partial_draft(qkv, ckv[0], ckv[1], m.inv, self.ws, self.spt, 0, bs, bch, self.blo, self.bhi, self.qpos,
                            M, m.G)
        return EK.combine(self.ws, self.spt, self.out, st.B, m.hkv, m.G, M)


class CompactSelection(Selection):
    """snapkvc<W>: SnapKV-W (same selection as snapkv<W>) in a compacted contiguous buffer (module doc)"""
    compact = True  # read by the FlashInfer path (experiments/39_fi_e2e): page 64 over ckv instead of page 1 + indices

    def __init__(self, name, m, st, cb=None):
        AttentionBackend.__init__(self, name, m, st)
        self.cb = cb
        self.stream = False
        self.W = int(name[7:])

    @classmethod
    def matches(cls, name):
        return name.startswith("snapkvc") and name[7:].isdigit()

    def _alloc(self, B, hkv, Pl, dev):
        super()._alloc(B, hkv, Pl, dev)
        st = self.st
        nsel = [min(self.W - WIN, P - WIN) for P in Pl]
        gmax = st.cap - st.gen - 2  # State.cap = gen + gmax + 2
        # largest row: nsel_b + WIN + (qpos - P_b) with qpos < P_b + gen + 2 gmax + 2 (the target cache bound of e2e_real)
        self.Tc = -(-(max(nsel) + WIN + st.gen + 2 * gmax + 2) // 64) * 64
        self.nsel_b = nsel
        self.ckv = torch.zeros(NL, 2, B, hkv, self.Tc, D, dtype=torch.bfloat16, device=dev)
        self.coff = torch.tensor([n - (P - WIN) for n, P in zip(nsel, Pl)], dtype=torch.int32, device=dev)

    def _after_layer(self, tc, l):
        """compaction copy of layer l (inside build, so timed as compress): selected rows + window [P - 32, P)"""
        hkv = self.m.hkv
        for b, P in enumerate(self.st.P_list):
            n = self.nsel_b[b]
            src = tc[l, :, b]  # [2, hkv, T, D]
            ix = self.idx[l, b, :, :n].long()
            self.ckv[l, :, b, :, :n] = torch.gather(src, 2, ix[None, :, :, None].expand(2, hkv, n, D))
            self.ckv[l, :, b, :, n:n + WIN] = src[:, :, P - WIN:P]

    def on_round(self, st, gamma):
        """target K / V of the gamma + 1 positions verified this round ([old_len, old_len + gamma] of the target cache)
        -> rows + coff (rejected positions are rewritten by the next draft step before they are read)"""
        G1 = gamma + 1
        jj = torch.arange(G1, device="cuda", dtype=torch.int64)
        bix = torch.arange(st.B, device="cuda")[:, None].expand(st.B, G1)
        tc, ckv, coff = st.tc, self.ckv, self.coff

        def enc_fn():
            pos = st.old_len[:, None].long() + jj
            ckv[:, :, bix, :, pos + coff[:, None].long()] = tc[:, :, bix, :, pos]
        return enc_fn

    def free(self):
        super().free()
        for k in ("ckv", "coff"):
            if hasattr(self, k):
                delattr(self, k)

    def step(self, M, m0=0, plan=None):
        return CSelStep(self, M, m0, plan)

    def memory_bytes(self):
        return {"idx": tbytes(getattr(self, "idx", None), getattr(self, "nidx", None)),
                "compact_kv": tbytes(getattr(self, "ckv", None), getattr(self, "coff", None))}

    def describe(self):
        return {"name": self.name, "kind": self.kind, "compact": True,
                "window": f"compacted bf16 buffer [NL, 2, B, Hkv, Tc={getattr(self, 'Tc', None)}, D]: selected tokens + "
                          "window [P - 32, P) copied at build, generated tokens appended (draft rows written by the draft, "
                          "verified rows copied from the target cache per round = encode); idx kept for checks only"}

    @classmethod
    def reference_kv(cls, name):
        """same selected set and window as snapkv<W>: tau snapkv<W>"""
        return "snapkv" + name[7:]
