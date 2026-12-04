"""E11 e2e (opt-in): the reported VQ KV draft in the REAL e2e decode loop = e2e_real.py + the vqb draft + its records.

Restructure step 2b (2026-12-03): the draft itself (format, encoders, vqgen_l4 kernel build, attention, plan tuning,
selftest) is the attention backend specrq/attn/vqb.py (config name vqp<tag>b128kvL<k>+r<R>, see there; the codebook
template d / K per stage comes from the file); the loop is specrq/specdec (attention-agnostic). This file is the DRIVER:
the e2e_real CLI plus
  --vqb_key KEY            l4 kernel key (any FC is forced to 0, PS must be 0, E0 must be 1; RG 1 is added) for the vqb
                           configs whose template matches its D / LK / S / LK2; default by device and template
                           (specrq.attn.vqb.default_key: configs/defaults.toml kernel.sm_90 / kernel.sm_89 for d4K256)
  --vqb_key TPL=KEY[,TPL=KEY ..]   per template (e.g. d8K256=..., d8K256+K16=...; may be repeated)
  --vqb_splits 1 2 4 ..    VQ split counts tried by the tuner (default kernel.splits)
  --vqb_splits wave|pow2   VQ split candidate mode (default kernel.splits_mode = wave: kernel.splits plus wave-based splits,
                           grid ~ w x SMs x resident blocks, w 1-4; vqb.py); pow2 = kernel.splits only (the pre-2026-12-04
                           behaviour); a numeric list also means pow2 mode with exactly those splits
  selftest                 the vqb kernel path vs an fp32 reference on synthetic ragged data, on every rank before the
                           model loads, once per (tag, k) of the vqb configs in --configs (none: the h4o4 one, as
                           before); failure aborts ('[vqb] selftest ...' log lines, draft_tune.vqb.selftest)
  plan cache               env VQB_PLAN_CACHE=<json> (else kernel.plan_cache) pins the tuned attention plans per (device,
                           world, M, B, T, prompt lengths, draft) for the process and for later processes (A50;
                           specrq/specdec/plan_cache.py)
  memory record            r["mem"] of every config (below)
Every config name of e2e_real works here too (ar, snapkv<W>, stream<W>, vqpL<k>+r<R>, hyb..).
Defaults (2026-12): configs/defaults.toml via tools/cfg.py (defaults -> host profile -> env SR_PRESET -> SR_* env):
[kernel] encoder / plan_cache / splits / cuda_home_search / sm_<cc>.key, [paths] cb_dir / vqb_build, [host] cuda_home /
compile_jobs. The env inputs (VQB_ENC, VQB_PLAN_CACHE, VQB_CUDA_HOME, L4_JOBS) still win. Resolved config + hash: log
line '[vqb] cfg ..' and draft_tune.vqb.cfg.
Old module names (KEYS, OPT, ENC, CFG, cb_path, build, build_enc, encode_blocks, selftest, VQBDraft, VQBAttn, ...) are
re-exported from specrq.attn.vqb for the tests / benches that import this file.
Usage: torchrun --nproc_per_node N experiments/26_magicvq/e2e_vqb.py <e2e_real args> [--vqb_key KEY]
       [--vqb_splits 1 2 4 ..] --configs ar vqph4o4b128kvL1+r128:6 ...
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import e2e_kern as EK  # noqa: E402,F401  (alias of specrq.attn.kern)
import e2e_real as ER  # noqa: E402  (driver: CLI / main; puts the repo root on sys.path)

import specrq.attn as A  # noqa: E402
from specrq.attn import vqb as VQ  # noqa: E402
from specrq.attn.vqb import (BLK, CFG, CFG_HASH, CFGM, ENC, ENC_EXT, KEY_4090_AX, KEYS, OPT, Fmt, _ce_load,  # noqa: E402,F401
                             _cuda_home, _rank0_first, _vqb_enc, _vqb_enc2, _vqb_mean, build, build_enc, cb_path,
                             decode_codes, draft_reference, encode_blocks, encode_blocks_v1, kernel_attr, parse_key,
                             ref_attention, rg_cfg, rg_key, selftest, vq_candidates)
from specrq.specdec import loop as L  # noqa: E402
from specrq.specdec import model as M  # noqa: E402
from specrq.specdec import plan_cache as PC  # noqa: E402

NL, D, SINKS = M.NL, M.D, ER.SINKS


def VQBDraft(name, m, st, cb):  # old constructor name: any config name -> its backend
    return A.make(name, m, st, cb)


def VQBAttn(m, st, M_, m0=0, draft=None, plan=None):  # old constructor name: the attention step of one call site
    return L.Attn(m, st, M_, m0, draft, plan)


def cached_tune(inner):
    """plan cache (specrq/specdec/plan_cache.py) at env VQB_PLAN_CACHE, else kernel.plan_cache; off: inner itself"""
    return PC.cached_tune(inner, os.environ.get("VQB_PLAN_CACHE") or CFG["kernel"]["plan_cache"])


tune_plan = L.tune_plan

# ------------------------------------------------------------------------------------------------------ memory
# HBM breakdown (supervisor 11-30): allocator reads (memory_allocated / reserved / max_memory_allocated, after a device
# sync) at fixed boundaries, all outside the timed decode loops, plus theoretical sizes from tensor shapes. Output:
# r["mem"] of every config (AR included), with the process-level boundaries repeated in each. Boundaries:
#   process : after_target_weights (Shard), after_draft_int4 (e2e_w4.W4), after_kv_alloc (State: target bf16
#             cache [L, 2, B, Hkv, T, D] allocated), after_prefill (State.set_prompts, called right after the prefill loop)
#   config  : before_build / after_build (first build call of the draft backend = the draft cache allocation + prefill
#             encode or SnapKV selection), after_capture:<graph> (every CUDA-graph capture: draft / verify / accept /
#             encode graphs; the AR graph; includes the attention step workspaces and the graph pools; tune_plan runs
#             before the captures and frees its own objects), end (after the timed reps).
#   peaks   : peak_pre_capture = max allocated from the config start through the last capture (tune_plan, capture
#             warm-ups), peak_decode = max allocated over the timed reps only (the peak counter is reset after each
#             capture; e2e_real's r["peak_GiB"] keeps its meaning = the max of both, via PeakDict).
#   theory  : draft_theory = the backend's memory_bytes() in GiB + describe() notes.
GIB = 2 ** 30
MEM = {"process": [], "theory": {}, "cfg": None}
_ATTN = []  # weakrefs to attention steps (workspace bytes alive at capture time)


def mread(at, **extra):
    torch.cuda.synchronize()
    x = {"at": at, "alloc_GiB": torch.cuda.memory_allocated() / GIB, "reserved_GiB": torch.cuda.memory_reserved() / GIB,
         "max_alloc_GiB": torch.cuda.max_memory_allocated() / GIB}
    x.update(extra)
    return x


def tbytes(*ts):
    return sum(t.numel() * t.element_size() for t in ts if isinstance(t, torch.Tensor))


def ws_alive_GiB():
    tot, seen = 0, set()
    for w in _ATTN:
        a = w()
        if a is None or id(a.ws) in seen:
            continue
        seen.add(id(a.ws))
        tot += tbytes(*a.ws[:3])
    return tot / GIB


class PeakDict(dict):
    """run_spec's result dict: e2e_real.main sets r["peak_GiB"] = max_memory_allocated() after run_spec; the counter was
    reset after the last capture, so keep the config-wide max (= the value without the resets)"""
    pre = 0.0

    def __setitem__(self, k, v):
        if k == "peak_GiB":
            v = max(v, self.pre)
        super().__setitem__(k, v)


def cfg_mem_begin(kind):
    MEM["cfg"] = {"kind": kind, "boundaries": [], "captures": [], "peak_pre": 0.0}


def draft_theory(d):
    if d is None:
        return {}
    t = {"kind": d.kind}
    t.update({f"{k}_GiB": v / GIB for k, v in d.memory_bytes().items()})
    t.update({k: v for k, v in d.describe().items() if k not in ("name", "kind")})
    t["total_GiB"] = sum(v for kk, v in t.items() if kk.endswith("_GiB"))
    return t


def cfg_mem_end(r, draft=None):
    c = MEM["cfg"]
    if c is None:
        return
    c["boundaries"].append(mread("end"))
    c["peak_decode_GiB"] = torch.cuda.max_memory_allocated() / GIB
    c["peak_pre_capture_GiB"] = c.pop("peak_pre")
    c["draft_theory"] = draft_theory(draft)
    r["mem"] = {"process": MEM["process"], "theory": MEM["theory"], **c}
    MEM["cfg"] = None


# ------------------------------------------------------------------------------------------------------------ main
def main():
    A.load_plugins()  # user backends (env SR_ATTN_MODULES / --attn_module FILE); e2e_real.main finds them loaded
    argv = sys.argv
    while "--vqb_key" in argv:
        i = argv.index("--vqb_key")
        VQ.set_keys(argv[i + 1])
        del argv[i:i + 2]
    if "--vqb_splits" in argv:
        i = argv.index("--vqb_splits")
        if i + 1 < len(argv) and argv[i + 1] in ("wave", "pow2"):  # candidate mode (default kernel.splits_mode)
            OPT["splits_mode"] = argv[i + 1]
            del argv[i:i + 2]
        else:  # an explicit split list: exactly those splits (pow2 mode, as before 2026-12-04)
            j = i + 1
            while j < len(argv) and argv[j].isdigit():
                j += 1
            OPT["splits"] = [int(x) for x in argv[i + 1:j]]
            OPT["splits_mode"] = "pow2"
            del argv[i:j]
    import weakref
    orig_attn = L.Attn

    def attn(m, st, M_, m0=0, draft=None, plan=None):  # every attention step (workspace bytes for the memory record)
        a = orig_attn(m, st, M_, m0, draft, plan)
        _ATTN.append(weakref.ref(a))
        return a
    L.Attn = attn
    L.tune_plan = cached_tune(L.tune_plan)

    # vqb configs of this run (tag, k): one selftest each (none -> the h4o4 selftest, as before)
    cfgs = argv[argv.index("--configs") + 1:] if "--configs" in argv else []
    cfgs = cfgs[:next((j for j, x in enumerate(cfgs) if x.startswith("--")), len(cfgs))]
    tpls = sorted({VQ.parse_name(c.split(":")[0])[:2] for c in cfgs if VQ.parse_name(c.split(":")[0])})

    class ShardST(L.Shard):  # selftest before the model weights load (after process-group init)
        def __init__(self):
            torch.cuda.set_device(M.RANK)
            if OPT["key"] is None:
                OPT["key"] = KEYS.get(tuple(torch.cuda.get_device_capability()))
            M.log(f"[vqb] cfg {CFG_HASH} profile {CFG['_meta']['profile']} preset {CFG['_meta']['preset']} "
                  f"key {OPT['key']} enc {ENC['impl']} plan_cache {os.environ.get('VQB_PLAN_CACHE') or CFG['kernel']['plan_cache'] or '-'}"
                  + (f" keys {VQ.OPT_TPL}" if VQ.OPT_TPL else "") + (f" tag keys {VQ.OPT_TAG}" if VQ.OPT_TAG else "")
                  + f" vq splits {OPT.get('splits_mode', 'pow2')}")
            recs = {}
            for tag, lv in (tpls or [("h4o4", 1)]):
                t0 = time.time()
                st = selftest(tag=tag, level=lv)
                st["sec"] = round(time.time() - t0, 1)
                recs[f"{tag}:L{lv}"] = st
                M.log(f"[vqb] selftest {'PASS' if st['pass'] else 'FAIL'} key {st['key']}"
                      + (f" ({tag} L{lv} {st['template']}, {st['key_source']})" if tpls else "") + ": "
                      + "; ".join(f"q{c['qpos']} vhi{c['vhi']} rel {c['rel_max']:.2e}/{c['rel_mean']:.2e}"
                                  for c in st["cases"]))
                assert st["pass"], st
            VQ.SELFTEST = recs if tpls else recs["h4o4:L1"]
            super().__init__()

    class ShardM(ShardST):
        def __init__(self):
            super().__init__()
            MEM["process"].append(mread("after_target_weights"))
            MEM["theory"]["target_weights_GiB"] = (sum(tbytes(*L_.values()) for L_ in self.layers)
                                                   + tbytes(self.embed, self.lm_head, self.norm, self.inv)) / GIB
    L.Shard = ShardM
    import e2e_w4

    class W4M(e2e_w4.W4):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            MEM["process"].append(mread("after_draft_int4"))
            MEM["theory"]["draft_int4_GiB"] = self.gib
    e2e_w4.W4 = W4M

    class StateM(L.State):
        def __init__(self, m, B, T, gen, gmax):
            super().__init__(m, B, T, gen, gmax)
            MEM["process"].append(mread("after_kv_alloc"))
            MEM["theory"]["target_kv_bf16_GiB"] = tbytes(self.tc) / GIB
            MEM["theory"]["kv_shape"] = list(self.tc.shape)

        def set_prompts(self, P_list, g0):
            super().set_prompts(P_list, g0)
            MEM["process"].append(mread("after_prefill", P=list(P_list)))
    L.State = StateM
    orig_capture, orig_run_spec, orig_run_ar = L.capture, L.run_spec, L.run_ar

    def capture(fn, pool):
        g = orig_capture(fn, pool)
        c = MEM["cfg"]
        if c is not None:
            c["peak_pre"] = max(c["peak_pre"], torch.cuda.max_memory_allocated() / GIB)
            c["captures"].append(mread(f"after_capture:{getattr(fn, '__name__', 'fn')}", ws_alive_GiB=ws_alive_GiB()))
            torch.cuda.reset_peak_memory_stats()
        return g

    def run_spec(m, st, draft, gamma, reps, modes=("static",)):
        if MEM["cfg"] is None:
            cfg_mem_begin(draft.kind)
        base, out, lg = orig_run_spec(m, st, draft, gamma, reps, modes)
        pre = MEM["cfg"]["peak_pre"]
        r = PeakDict(base)
        r.pre = pre
        cfg_mem_end(r, draft)
        return r, out, lg

    def run_ar(m, st, reps, K=8):
        cfg_mem_begin("ar")
        r, outs = orig_run_ar(m, st, reps, K)
        cfg_mem_end(r)
        return r, outs
    L.capture, L.run_spec, L.run_ar = capture, run_spec, run_ar

    def make_draft(name, m, st, cb):  # config memory record starts before the draft backend is made
        cfg_mem_begin("draft")
        d = A.make(name, m, st, cb)
        build, dref = type(d).build, weakref.ref(d)  # no reference cycle: `del d` in e2e_real.main frees the backend

        def build_m(tc, qlast):  # first build: allocator reads around it
            b = dref()
            first = not getattr(b, "_built", False)
            if first and MEM["cfg"] is not None:
                MEM["cfg"]["boundaries"].append(mread("before_build"))
            build(b, tc, qlast)
            if first and MEM["cfg"] is not None:
                MEM["cfg"]["boundaries"].append(mread("after_build"))
            b._built = True
        d.build = build_m
        return d
    ER.make_draft = make_draft
    ER.main()


if __name__ == "__main__":
    main()
