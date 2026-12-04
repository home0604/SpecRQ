"""Full bf16 attention over the target cache: the target's verify / AR attention (restructure step 2b; the d = None path
of the former e2e_real.Attn). The opt-in FlashInfer M = 1 path (--bf16_attn fi) attaches to these steps from the
loop (experiments/39_fi_e2e handler as step.fi)."""
from __future__ import annotations

import torch

from . import kern as EK
from .base import D, AttentionBackend, Step


class FullStep(Step):
    def __init__(self, be, M, m0, plan):
        m, st = be.m, be.st
        self.m, self.st, self.M, self.m0, self.d = m, st, M, m0, None
        B, hkv = st.B, m.hkv
        dev = "cuda"
        self.qpos = torch.zeros(B, dtype=torch.int32, device=dev)
        self.blo = torch.zeros(B, dtype=torch.int32, device=dev)
        self.bhi = torch.zeros(B, dtype=torch.int32, device=dev)
        self.vhi = torch.zeros(B * hkv, dtype=torch.int32, device=dev)
        self.out = torch.empty(B * M, m.hq * D, dtype=torch.bfloat16, device=dev)
        self.plan = plan  # ((bf_splits, bf_chunk), None)
        (bs, _), vq = plan
        self.spt = bs + (16 * vq[0] if vq else 0)
        self.ws = EK.workspace(B, hkv, m.G, M, self.spt)

    def _prep(self):
        self.bhi.copy_(self.qpos + self.M)

    def attend(self, qkv, l):
        m, st, M = self.m, self.st, self.M
        tcl = st.tc[l]
        EK.append_kv(qkv, tcl, m.inv, self.qpos, M, m.hq)
        (bs, bch), _ = self.plan
        EK.bf_partial(qkv, tcl[0], tcl[1], m.inv, self.ws, self.spt, 0, bs, bch, self.blo, self.bhi, self.qpos, M, m.G)
        return EK.combine(self.ws, self.spt, self.out, st.B, m.hkv, m.G, M)


class FullAttention(AttentionBackend):
    """exact attention over every cached position [0, qpos + m] (no draft structures)."""
    kind = "full"
    is_target = True

    @classmethod
    def matches(cls, name):
        return name in ("ar", "full", "bf16")

    def step(self, M, m0=0, plan=None):
        return FullStep(self, M, m0, plan)

    def nv_max(self, st):
        return st.T, 0

    def describe(self):
        return {"name": self.name, "kind": self.kind, "window": "all positions, bf16 target cache"}

    @classmethod
    def reference_kv(cls, name):
        return "exact"


class W4Full(FullAttention):
    """w4full (E13 baselines, 2026-12-04): a DRAFT that reads the target's full bf16 KV (no KV compression), so the only
    draft approximation is its weights (INT4 Marlin with --draft_w4, as every other draft). Same steps as the target's
    M = 1 attention (all positions [0, qpos] of the target cache; the draft's own rows are appended to it and overwritten
    by the verify); no draft structures, no extra memory, no per-round work. A separate name from 'ar' so its plans and
    records are its own (plan cache key 'w4full'). fi_capable: with --bf16_attn the FlashInfer path takes its M = 1 steps
    exactly as the AR step (page 64 over the target cache, experiments/39_fi_e2e). tau view: exact."""
    kind = "w4full"
    is_target = False
    fi_capable = True

    @classmethod
    def matches(cls, name):
        return name == "w4full"

    def describe(self):
        return {"name": self.name, "kind": self.kind,
                "window": "all positions, the target's bf16 cache (draft weights from --draft_w4; no extra KV)"}
