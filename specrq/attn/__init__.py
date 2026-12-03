"""Attention backends of the spec-dec loop (restructure step 2b, 2026-12-03). Interface: specrq/attn/base.py.

make(name, m, st, cb=None) builds a backend from a config name (the names of the e2e drivers):
  ar | full | bf16            full.FullAttention      target attention (verify / AR), all positions bf16
  snapkv<W>, stream<W>        select.Selection        SnapKV-W / StreamingLLM-W token selection
  hyb<W>p[L<k>]               rq.Hybrid               SnapKV set bf16 + RQ-k codes for the rest of the prompt
  vqpL<k>+r<R>                rq.RQDraft              old 'p'-format RQ draft (lut_rag / p3 / vqmma kernels)
  vqp<tag>b128kvL1+r<R>       vqb.VQB                 the reported d4 K256 block-mean VQ draft (vqgen_l4 kernel)
register(cls) adds a backend class (cls.matches(name) -> bool, cls(name, m, st, cb=None)); later registrations win.
Teacher-forced tau of a config: cls.reference_kv(name) -> its tau draft name / spec (specrq.tau.views resolves e2e
names through it, so `lb_tau.py --drafts stream512 vqph4o4b128kvL1+r128` works without tau-specific code).
Modules are imported on first use (kern / triton only when a backend is made).
"""
from __future__ import annotations

import importlib

_BUILTIN = [("full", "FullAttention"), ("select", "Selection"), ("rq", "Hybrid"), ("rq", "RQDraft"), ("vqb", "VQB")]
_EXTRA = []


def register(cls):
    _EXTRA.append(cls)
    return cls


def backends():
    """registered classes first (latest first), then the built-ins (imported lazily, in order)"""
    yield from reversed(_EXTRA)
    for mod, c in _BUILTIN:
        yield getattr(importlib.import_module(f"specrq.attn.{mod}"), c)


def lookup(name):
    for cls in backends():
        if cls.matches(name):
            return cls
    raise ValueError(f"unknown attention backend {name!r}")


def make(name, m, st, cb=None, **kw):
    return lookup(name)(name, m, st, cb=cb, **kw)
