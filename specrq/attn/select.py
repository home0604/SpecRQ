"""Token-selection drafts over the target bf16 cache (restructure step 2b; the snapkv / stream kinds of the former
e2e_real.Draft / Attn):
  snapkv<W>  SnapKV selection (last 32 prompt queries, softmax, pool 5, sum over the group; = tau_eval snap_select)
             -> index list of W - 32 positions per (layer, seq, kv-head); the draft reads those positions + the window
             [P - 32, qpos] straight from the target cache (no copy).
  stream<W>  StreamingLLM-W (MagicDec): 16 sinks + the last W - 16 prompt tokens, then the growing window.
Both have kind 'snapkv' (the FlashInfer path keys on it). The hybrid draft (hyb..) extends Selection in rq.py.
tau views (reference_kv): snapkv<W> = tau snapkv<W>; stream<W> -> tau evict<W>, whose window slides (16 sinks + the last
W - 16 positions before each query) where stream<W> keeps [P - W + 16, P) and appends the generated tokens.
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
        return name.startswith("snapkv") or name.startswith("stream")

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
