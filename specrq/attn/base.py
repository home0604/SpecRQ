"""Attention backend interface of the spec-dec loop (restructure step 2b, 2026-12-03).

The loop (specrq/specdec) talks to attention only through two objects:

  AttentionBackend   one attention variant for a whole run (the target's full bf16 attention, or a draft: SnapKV,
                     StreamingLLM, VQ, ...). Owns its draft-side structures (index lists, codes, codebooks) and the
                     runtime build of its kernels.
  Step               one attention call site of a captured graph: a draft step j (M = 1, query offset m0 = j), the
                     verify (M = gamma + 1) or the AR step. Created by backend.step(M, m0, plan). Device-side
                     positions only, so one captured graph serves every round:
                       prep(length)      in graph, before the forward: qpos = length + m0, then the backend's ranges
                       attend(qkv, l)    = __call__(qkv, l): append the rows' K / V to the target cache at qpos and
                                         return the attention output [B * M, Hq * D] of layer l

Backend methods (the loop's timing phase in brackets):
  build(tc, qlast)          prefill-time selection / compression from the target cache ["compress"]
  on_reset()                after every State.reset() (rep start, tuning): back to the post-build state
  on_round(st, gamma)       per-round maintenance after acceptance, e.g. VQ encode of the block that became complete
                            ["encode"]: returns the graph body (a function named enc_fn) or None (nothing to do)
  step(M, m0, plan)         -> Step
  nv_max(st)                (max bf16 virtual length, max VQ length) at the end of the run, for the split candidates
  tune(M, timeit)           plan = ((bf16 splits, chunk), (vq splits, chunk) or None) and the tune record;
                            timeit(plan) -> ms of the attention of all layers (CUDA graph, provided by the loop)
  free()                    drop the draft structures (the loop builds one backend per config)
  memory_bytes()            {component: bytes} of the draft structures (the target cache is not counted)
  describe()                small dict: name, kind and notes (e.g. where the window is read from)
  reference_kv(name)        classmethod, the teacher-forced tau hook (restructure step 2c): the tau draft name (or a
                            spec dict of a kind registered in specrq.tau.views) whose view is what this config's
                            draft attends to; specrq.tau.views.draft_specs resolves e2e config names through it.
                            None = no tau view. Differences between the tau view and the e2e kernel are documented
                            on the backend (e.g. vqb 'vs tau', select stream vs evict).

Steps keep the attribute names of the former e2e_real.Attn (m, st, M, m0, d, qpos, blo, bhi, vhi, out, plan, spt,
ws, fi): the opt-in FlashInfer path (experiments/39_fi_e2e) and e2e_fuse read them. `fi` is that path's handler,
attached by the loop when it takes over the step (then prep / __call__ delegate to it).
"""
from __future__ import annotations

import torch

D = 128  # head dim (Llama-3.1-8B; the kernels assume 128)
NL = 32  # layers of the draft structures (Llama-3.1-8B, as e2e_real.NL)
SINKS, WIN = 16, 32  # attention sinks kept bf16 by the VQ / hyb drafts; SnapKV observation window (last prompt queries)


def tbytes(*ts):
    return sum(t.numel() * t.element_size() for t in ts if isinstance(t, torch.Tensor))


class Step:
    """one attention call site (see the module doc). Subclasses implement _prep() and attend(qkv, l)."""
    fi = None

    def prep(self, length):
        torch.add(length, self.m0, out=self.qpos)
        if self.fi is not None:
            return self.fi.prep()
        self._prep()

    def __call__(self, qkv, l):
        if self.fi is not None:
            return self.fi(qkv, l)
        return self.attend(qkv, l)

    def _prep(self):
        raise NotImplementedError

    def attend(self, qkv, l):
        raise NotImplementedError


class AttentionBackend:
    """base class: no-op hooks, generic plan tuning (specrq.attn.tune.generic). `kind` is a short family name."""
    kind = None
    is_target = False  # True only for the full attention of the target (verify / AR); its steps have d = None

    def __init__(self, name, m, st, cb=None):
        self.name, self.m, self.st, self.cb = name, m, st, cb

    @classmethod
    def matches(cls, name):
        return False

    # ---- lifecycle
    def build(self, tc, qlast):
        pass

    def on_reset(self):
        pass

    def on_round(self, st, gamma):
        return None

    def free(self):
        pass

    # ---- attention
    def step(self, M, m0=0, plan=None):
        raise NotImplementedError

    def nv_max(self, st):
        raise NotImplementedError

    def tune(self, M, timeit):
        from . import tune as T
        st = self.st
        nb, nvq = self.nv_max(st)
        return T.generic(self, st.B, self.m.hkv, nb, nvq, timeit)

    # ---- records
    def memory_bytes(self):
        return {}

    def describe(self):
        return {"name": self.name, "kind": self.kind}

    @classmethod
    def reference_kv(cls, name):
        """tau view of config `name`: a tau draft name (specrq/tau/views.py grammar) or a spec dict, None = none"""
        return None
