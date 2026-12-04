"""Attention backends of the spec-dec loop (restructure step 2b, 2026-12-03). Interface: specrq/attn/base.py.

make(name, m, st, cb=None) builds a backend from a config name (the names of the e2e drivers):
  ar | full | bf16            full.FullAttention      target attention (verify / AR), all positions bf16
  snapkv<W>, stream<W>        select.Selection        SnapKV-W / StreamingLLM-W token selection
  snapkvc<W>                  select.CompactSelection SnapKV-W, selected tokens compacted into a contiguous buffer
  hyb<W>p[L<k>]               rq.Hybrid               SnapKV set bf16 + RQ-k codes for the rest of the prompt
  vqpL<k>+r<R>                rq.RQDraft              old 'p'-format RQ draft (lut_rag / p3 / vqmma kernels)
  w4full                      full.W4Full             draft reading the target's full bf16 KV (weights-only draft)
  fp8kv[s1][+r<R>]            fp8kv.Fp8KV             e4m3 copy of the target KV (calibrated / scale-1 scales)
  kvq<b>[g<G>][+r<R>]         kvq.KVQ                 KIVI-style scalar INT<b> KV (post-RoPE K per channel, V per token)
  vqp<tag>b128kvL<k>+r<R>     vqb.VQB                 block-mean VQ draft (vqgen_l4 kernel); template (d 4 / 8, K <= 256,
                                                      1 / 2 stages) from the codebook file, e.g. the reported d4 K256
register(cls) adds a backend class (cls.matches(name) -> bool, cls(name, m, st, cb=None)); later registrations win.
Teacher-forced tau of a config: cls.reference_kv(name) -> its tau draft name / spec (specrq.tau.views resolves e2e
names through it, so `lb_tau.py --drafts stream512 vqph4o4b128kvL1+r128` works without tau-specific code).
Modules are imported on first use (kern / triton only when a backend is made).
Plug-ins: load_plugins() imports user backend modules (files or dotted names) from env SR_ATTN_MODULES (os.pathsep-
separated) and the CLI flag --attn_module X (repeatable; removed from argv). Each module calls register(cls) at import;
the e2e drivers (e2e_real / e2e_vqb) and the tau drivers (lb_tau / mt_tau / tau_eval / bmu_tau / v12_w4) call it first.
Template: examples/attn_recent.py; guide: docs/share/README.md "새 attention backend 추가하기".
"""
from __future__ import annotations

import hashlib
import importlib
import importlib.util
import os
import sys

_BUILTIN = [("full", "FullAttention"), ("full", "W4Full"), ("select", "Selection"), ("select", "CompactSelection"),
            ("rq", "Hybrid"), ("rq", "RQDraft"), ("vqb", "VQB"), ("fp8kv", "Fp8KV"),
            ("kvq", "KVQ")]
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


# ------------------------------------------------------------------------------------------------------------ plug-ins
ENV = "SR_ATTN_MODULES"
FLAG = "--attn_module"
PLUGINS = []  # loaded plug-ins: {"spec", "module", "file", "sha256"} (records: plugin_info())


def _load_one(spec):
    if spec.endswith(".py") or os.sep in spec:  # a file path (relative to the working directory)
        path = os.path.abspath(spec)
        if not os.path.isfile(path):
            raise FileNotFoundError(f"{ENV} / {FLAG}: no such file {spec!r} (cwd {os.getcwd()})")
        name = "sr_attn_plugin_" + os.path.splitext(os.path.basename(path))[0]
        mod = importlib.util.module_from_spec(importlib.util.spec_from_file_location(name, path))
        sys.modules[name] = mod
        mod.__spec__.loader.exec_module(mod)
        with open(path, "rb") as fh:
            digest = hashlib.sha256(fh.read()).hexdigest()[:16]
        return {"spec": spec, "module": name, "file": path, "sha256": digest}
    importlib.import_module(spec)  # a dotted module name on sys.path
    return {"spec": spec, "module": spec, "file": None, "sha256": None}


def load_plugins(argv=None):
    """import the plug-in modules named in env SR_ATTN_MODULES and by `--attn_module X` / `--attn_module=X` in argv
    (default sys.argv; the flag is removed from it in place so the driver's argparse never sees it). Idempotent: a
    module already loaded is skipped. Returns PLUGINS. Nothing set -> nothing happens (no import, no output)."""
    argv = sys.argv if argv is None else argv
    specs = [x for x in os.environ.get(ENV, "").split(os.pathsep) if x.strip()]
    i = 1
    while i < len(argv):
        if argv[i] == FLAG and i + 1 < len(argv):
            specs.append(argv[i + 1])
            del argv[i:i + 2]
        elif argv[i].startswith(FLAG + "="):
            specs.append(argv[i].split("=", 1)[1])
            del argv[i]
        else:
            i += 1
    seen = {p["spec"] for p in PLUGINS} | {p["file"] for p in PLUGINS if p["file"]}
    for sp in specs:
        sp = sp.strip()
        if sp in seen or os.path.abspath(sp) in seen:
            continue
        rec = _load_one(sp)
        PLUGINS.append(rec)
        seen |= {sp, rec["file"]}
        print(f"[attn] plug-in {sp} loaded ({rec['module']}"
              + (f", sha256 {rec['sha256']})" if rec["sha256"] else ")"), flush=True)
    return PLUGINS


def plugin_info():
    """list of the loaded plug-ins for result records (empty list = none; drivers add the record key only if non-empty)"""
    return [dict(p) for p in PLUGINS]
