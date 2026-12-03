"""Example attention backend (plug-in template): 'recent<W>' = sliding-window draft.

The draft reads 16 attention sinks + the W - 16 most recent positions up to its query (StreamingLLM-style, the window
slides with every draft step), all bf16 from the target cache. Copy this file, rename the class / name prefix, change
build() and attend(), and load it into the drivers without editing them:

  SR_ATTN_MODULES=examples/attn_recent.py  (several files: a.py:b.py)   or   --attn_module examples/attn_recent.py
  e2e : python -m torch.distributed.run --standalone --nproc_per_node 1 experiments/26_magicvq/e2e_vqb.py \
          --task pg19 --ctx 8192 --B 1 --gen 64 --reps 3 --tag mine --accounting all_active --configs ar recent512:3
  tau : python experiments/44_vq_pos/bmu_tau.py lb_tau.py --ctx 8192 --tasks e2e:pg19 --n 1 --G 10 --gen 64 \
          --min_gen 32 --run mine --drafts evict512 recent512 recentv512

Interface: specrq/attn/base.py (AttentionBackend / Step). Kernels: specrq/attn/kern.py (append_kv, bf_partial, combine).
Two names, one e2e backend:
  recent<W>   tau view = the existing 'evict<W>' view (specrq/tau/views.py EvictView): the same positions, so no tau code
  recentv<W>  tau view = RecentView below, registered here: how to add a view when no existing one matches (it reads
              the same positions as evict<W>, so the three names must give the same tau; that is this template's check)
"""
import re

import torch

from specrq.attn import kern as EK
from specrq.attn import register
from specrq.attn.base import D, AttentionBackend, Step, tbytes
from specrq.tau.views import View, register_view

SINKS = 16


class RecentStep(Step):
    """one attention call site (a draft step, M = 1). Everything is a device tensor, so one CUDA graph serves every
    round: prep() runs inside the graph and moves the window with qpos."""

    def __init__(self, be, M, m0, plan):
        m, st = be.m, be.st
        self.m, self.st, self.M, self.m0, self.d = m, st, M, m0, be  # attribute names the loop expects
        B, dev = st.B, "cuda"
        self.qpos = torch.zeros(B, dtype=torch.int32, device=dev)  # position of the first query row (set by prep)
        self.blo = torch.zeros(B, dtype=torch.int32, device=dev)   # window [blo, bhi) of the target cache
        self.bhi = torch.zeros(B, dtype=torch.int32, device=dev)
        self.out = torch.empty(B * M, m.hq * D, dtype=torch.bfloat16, device=dev)
        self.plan = plan  # ((splits, chunk) of the bf16 kernel, None = no VQ part); chosen by tune()
        self.spt = plan[0][0]
        self.ws = EK.workspace(B, m.hkv, m.G, M, self.spt)

    def _prep(self):  # window = the W - 16 positions ending at the query, never overlapping the sinks
        torch.sub(self.qpos, self.d.win - 1, out=self.blo)
        self.blo.clamp_(min=SINKS)
        torch.add(self.qpos, self.M, out=self.bhi)

    def attend(self, qkv, l):
        m, st, M = self.m, self.st, self.M
        tcl = st.tc[l]  # target cache of layer l: [2 (K / V), B, Hkv, T, D] bf16, K post-RoPE
        EK.append_kv(qkv, tcl, m.inv, self.qpos, M, m.hq)  # this step's own K / V (the verify overwrites them)
        (bs, bch), _ = self.plan
        # keys = the index list (sinks) followed by the range [blo, bhi); causal limit qpos + row
        EK.bf_partial(qkv, tcl[0], tcl[1], m.inv, self.ws, self.spt, 0, bs, bch, self.blo, self.bhi, self.qpos,
                      M, m.G, self.d.sinks, self.d.nsinks)
        return EK.combine(self.ws, self.spt, self.out, st.B, m.hkv, m.G, M)  # merge the splits -> [B * M, Hq * D]


@register
class Recent(AttentionBackend):
    kind = "recent"  # family name in records (the opt-in FlashInfer path only takes kind 'snapkv')

    def __init__(self, name, m, st, cb=None):
        super().__init__(name, m, st, cb)
        self.W = int(re.fullmatch(r"recentv?(\d+)", name).group(1))
        self.win = self.W - SINKS

    @classmethod
    def matches(cls, name):  # config name -> this backend (registered plug-ins are tried before the built-ins)
        return re.fullmatch(r"recentv?\d+", name) is not None

    def build(self, tc, qlast):  # after the prefill (timed as 'compress'); called several times, allocate once
        if not hasattr(self, "sinks"):
            B, hkv = self.st.B, self.m.hkv
            self.sinks = torch.arange(SINKS, dtype=torch.int32, device="cuda").expand(B, hkv, SINKS).contiguous()
            self.nsinks = torch.full((B * hkv,), SINKS, dtype=torch.int32, device="cuda")

    def free(self):
        for k in ("sinks", "nsinks"):
            self.__dict__.pop(k, None)

    def step(self, M, m0=0, plan=None):
        return RecentStep(self, M, m0, plan)

    def nv_max(self, st):  # (max bf16 keys per query, max VQ keys): sizes the split candidates of tune()
        return self.W + 16, 0  # sinks + window (+ slack for the M - 1 extra rows of a multi-row step)

    def memory_bytes(self):
        return {"idx": tbytes(getattr(self, "sinks", None), getattr(self, "nsinks", None))}

    def describe(self):
        return {"name": self.name, "kind": self.kind, "window": f"{SINKS} sinks + last {self.win} positions, bf16"}

    @classmethod
    def reference_kv(cls, name):  # tau view: a tau draft name, or a spec dict of a registered view kind
        W = int(re.fullmatch(r"recentv?(\d+)", name).group(1))
        return f"evict{W}" if not name.startswith("recentv") else {"kind": "recent", "budget": W, "sinks": SINKS}


class RecentView(View):
    """tau view of recentv<W> (needed only when no existing view matches). Draft step m of a round queries position i
    and reads the context j <= i - m (the tau pass adds the draft's own in-round K / V itself). reference_kv returns
    parts(m) = a list of (K, V, mask(i0, i1) -> bool [i1 - i0, keys]) over the target's fp32 K (post-RoPE) / V."""
    kind = "recent"

    def reference_kv(self, lc, ctx):
        S, Wr = self.spec["sinks"], self.spec["budget"] - self.spec["sinks"]
        lo, Tt, ipos = max(S, lc.P - Wr - lc.G), lc.Tt, lc.ipos  # first window position any query can read
        jw = lc.jall[lo:Tt]

        def parts(m):
            win = lambda i0, i1: (jw[None, :] <= ipos[i0:i1, None] - m) & (jw[None, :] > ipos[i0:i1, None] - Wr)  # noqa: E731
            return [(lc.Kx[:S], lc.Vx[:S], lc.m_le(m, 0, S)), (lc.Kx[lo:Tt], lc.Vx[lo:Tt], win)]
        return parts


register_view("recent", RecentView)
