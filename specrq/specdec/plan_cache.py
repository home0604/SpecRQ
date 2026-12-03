"""Plan cache of the e2e loop's attention tuning (restructure step 2b; from experiments/26_magicvq/e2e_vqb.py
cached_tune, unchanged). Opt-in: wrap the loop's tune_plan, e.g. loop.tune_plan = cached_tune(loop.tune_plan, path).

Cause (A50): the verify plan is timing-tuned per config and per process; near-equal candidates (within 1-5 %) were
chosen differently in two fresh processes of the same shape (B4: verify (13, 2560) vs (9, 3648) at gamma 3), which
changes the verify numerics, hence near-tie greedy flips, outputs and tau. With the cache, attention plans (splits /
chunk, or the FlashInfer plan) are tuned once per key and then reused, within the process and by later processes.
Key: device, world size, M, B, T, prompt lengths, draft name ('target' for the verify / AR forward). Rank 0 decides and
broadcasts (all ranks use one plan). The tune info gets plan_cache = hit / miss and the key; on a hit the original
tune info is returned.
"""
from __future__ import annotations

import hashlib
import json
import os

import torch

from . import model as MD


def _tup(x):
    return tuple(_tup(y) for y in x) if isinstance(x, (list, tuple)) else x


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
        mem[key] = json.loads(json.dumps(ent, default=str))
        if MD.RANK == 0:
            allp = json.load(open(path)) if os.path.exists(path) else {}
            allp[key] = mem[key]
            tmp = f"{path}.tmp{os.getpid()}"
            json.dump(allp, open(tmp, "w"), indent=1, default=str)
            os.replace(tmp, path)
        return plan, dict(info, plan_cache="miss", plan_key=key)
    return tp
