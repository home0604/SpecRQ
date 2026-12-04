"""Plan cache of the e2e loop's attention tuning (restructure step 2b; from experiments/26_magicvq/e2e_vqb.py
cached_tune, unchanged). Opt-in: wrap the loop's tune_plan, e.g. loop.tune_plan = cached_tune(loop.tune_plan, path).

Cause (A50): the verify plan is timing-tuned per config and per process; near-equal candidates (within 1-5 %) were
chosen differently in two fresh processes of the same shape (B4: verify (13, 2560) vs (9, 3648) at gamma 3), which
changes the verify numerics, hence near-tie greedy flips, outputs and tau. With the cache, attention plans (splits /
chunk, or the FlashInfer plan) are tuned once per key and then reused, within the process and by later processes.
Key: device, world size, M, B, T, prompt lengths, draft name ('target' for the verify / AR forward). Rank 0 decides and
broadcasts (all ranks use one plan). The tune info gets plan_cache = hit / miss and the key; on a hit the original
tune info is returned.
Guard (2026-12-04): new entries of the call sites the opt-in FlashInfer path can take (M = 1 target / AR step and
SnapKV-kind draft steps; since 2026-12-04 also drafts with fi_capable: w4full, fp8kv) record the --bf16_attn mode they were tuned with (bf16_attn = null / fi / fi_force); a hit whose
recorded mode differs from this process's raises instead of being used (a FlashInfer plan in a run without --bf16_attn
would launch zero bf16 splits; an 'ours' plan of a 'fi' run would bypass fi_force). Keys are unchanged, so runs of
different modes need their own cache file for those entries (the other entries - VQ drafts, verify - do not depend on
the mode and may be copied between the files). Older entries (no field) are used as before, except a FlashInfer plan
((0, 0), None) in a run without --bf16_attn.
"""
from __future__ import annotations

import hashlib
import json
import os

import torch

from . import model as MD


def _tup(x):
    return tuple(_tup(y) for y in x) if isinstance(x, (list, tuple)) else x


def _fi_mode():
    """--bf16_attn mode of this process (specrq.specdec.loop.FI.MODE) or None"""
    from . import loop
    return getattr(loop.FI, "MODE", None) if loop.FI is not None else None


def cached_tune(inner, path):
    """inner: tune_plan(m, st, M, draft, reps=5) -> (plan, info); path: json file ('' / None = no cache: inner)"""
    if not path:
        return inner
    import torch.distributed as dist
    mem = {}
    depth = [0]  # fi_e2e.tune_plan calls the loop's tune_plan (= this wrapper) for its own candidates: no caching there

    def tp(m, st, M, draft, reps=5):
        if depth[0]:
            return inner(m, st, M, draft, reps)
        name = "target" if draft is None else draft.name
        key = (f"{torch.cuda.get_device_name()}|ws{dist.get_world_size()}|M{M}|B{st.B}|T{st.T}|"
               f"P{hashlib.md5(str(list(st.P_list)).encode()).hexdigest()[:10]}|{name}")
        hit = mem.get(key)
        if hit is None and MD.RANK == 0 and os.path.exists(path):
            hit = json.load(open(path)).get(key)
        obj = [hit]
        dist.broadcast_object_list(obj, src=0)
        hit = obj[0]
        mode = _fi_mode()
        fi_dep = M == 1 and (draft is None or getattr(draft, "kind", None) == "snapkv"
                             or bool(getattr(draft, "fi_capable", False)))  # = fi_e2e.handles
        if hit is not None and fi_dep and (hit.get("bf16_attn", mode) != mode or
                                           (mode is None and "bf16_attn" not in hit and _tup(hit["plan"])[0] == (0, 0))):
            raise RuntimeError(f"plan cache {path}: entry {key} was tuned with bf16_attn={hit.get('bf16_attn')}, this "
                               f"run has bf16_attn={mode}; use one VQB_PLAN_CACHE file per --bf16_attn mode")
        if hit is not None:
            st.reset()
            if draft is not None and hasattr(draft, "on_reset"):
                draft.on_reset()
            mem[key] = hit
            return _tup(hit["plan"]), dict(hit["info"], plan_cache="hit", plan_key=key)
        depth[0] += 1
        try:
            plan, info = inner(m, st, M, draft, reps)
        finally:
            depth[0] -= 1
        ent = {"plan": plan, "info": info}
        if fi_dep:
            ent["bf16_attn"] = mode  # guard above (cache file only; records unchanged)
        mem[key] = json.loads(json.dumps(ent, default=str))
        if MD.RANK == 0:
            allp = json.load(open(path)) if os.path.exists(path) else {}
            allp[key] = mem[key]
            tmp = f"{path}.tmp{os.getpid()}"
            json.dump(allp, open(tmp, "w"), indent=1, default=str)
            os.replace(tmp, path)
        return plan, dict(info, plan_cache="miss", plan_key=key)
    return tp
