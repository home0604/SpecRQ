"""Attention-agnostic e2e self-speculative decoding loop (restructure step 2b; moved from
experiments/26_magicvq/e2e_real.py). The loop knows attention only through specrq.attn backends / steps:

  per round   [gamma draft steps (draft backend steps, m0 = j)] -> [verify gamma + 1 (target steps)] -> [greedy
              acceptance on device: accepted prefix, bonus token, per-sequence lengths advance by a + 1 (ragged)] ->
              [draft.on_round body, e.g. VQ encode of the block completed this round] -> host reads a done flag (one
              sync per round). Each phase is one CUDA graph with device-side lengths.
  draft rows' own K / V are written into the target cache at their positions (overwritten by the verify), so the
  window / in-round tokens are bf16 exactly as in tau_eval.
  accounting  'static': sequences that reached `gen` tokens are frozen (they still occupy their rows until the slowest
              sequence finishes); 'all_active' (MagicDec official): no row is frozen, the batch stops when the longest
              row has >= gen tokens, throughput = all tokens of all rows / decode wall. Both modes share plans and the
              draft / verify / encode graphs; only the accept graph differs; reps interleaved.
  AR baseline same model code, same kernels (target backend steps, splits tuned the same way), CUDA graphs of K = 8
              steps, no per-step host sync.
Timing: rep 0 = warm-up (excluded); CUDA events per graph segment for the breakdown; host = wall - GPU segments.

This module is also the namespace `E` that the opt-in experiment hooks receive (e2e_w4.make_forward, e2e_fuse.install,
experiments/39_fi_e2e): they read and replace the module globals below, which the loop reads at call time.
  forward     target / AR forward (e2e_fuse --fuse replaces it)
  DRAFT_FWD   draft forward (None = forward; e2e_w4 --draft_w4 / e2e_fuse set it)
  FI          opt-in FlashInfer M = 1 bf16 path (experiments/39_fi_e2e module) or None
  SOFT_REP    record instead of abort when a rep's output differs from rep 0 (--soft_rep_check)
  LEGACY_T    the pre-fix cache length is allowed to overflow (--legacy_T)
RANK / WORLD resolve to specrq.specdec.model (set by the driver).
"""
from __future__ import annotations

import statistics
import sys
import time

import torch
import torch.distributed as dist

from specrq.attn.base import SINKS, WIN  # noqa: F401  (E namespace)
from specrq.attn.full import FullAttention

from . import model as MD
from .model import (D, EOS, HID, HKVA, HQA, INTER, NL, VOCAB, Shard, allreduce, allreduce_max, embed,  # noqa: F401
                    gargmax, layer_post, log, prefill, rms)

forward = MD.forward
DRAFT_FWD = None
FI = None
SOFT_REP = False
LEGACY_T = False


def __getattr__(name):  # E.RANK / E.WORLD (e2e_fuse, fi_e2e) -> the live values of the model module
    if name in ("RANK", "WORLD"):
        return getattr(MD, name)
    raise AttributeError(name)


def _E():
    return sys.modules[__name__]


# ---------------------------------------------------------------------------------------------------------- state
class State:
    def __init__(self, m, B, T, gen, gmax):
        self.B, self.T, self.gen = B, T, gen
        dev = "cuda"
        self.tc = torch.empty(NL, 2, B, m.hkv, T, D, dtype=torch.bfloat16, device=dev)
        self.length = torch.zeros(B, dtype=torch.int32, device=dev)
        self.old_len = torch.zeros(B, dtype=torch.int32, device=dev)
        self.ngen = torch.zeros(B, dtype=torch.int64, device=dev)
        self.cap = gen + gmax + 2
        self.out = torch.zeros(B, self.cap, dtype=torch.int64, device=dev)
        self.cur = torch.zeros(B, dtype=torch.int64, device=dev)
        self.done = torch.zeros(1, dtype=torch.int32, device=dev)
        self.rc = torch.zeros(1, dtype=torch.int64, device=dev)
        self.acc_log = torch.full((gen + 2, B), -2, dtype=torch.int64, device=dev)

    def set_prompts(self, P_list, g0):
        self.P_list = P_list
        self.Pmax = max(P_list)
        self.P = torch.tensor(P_list, dtype=torch.int32, device="cuda")
        self.Pm32 = self.P - WIN
        self.g0 = g0

    def reset(self):
        self.length.copy_(self.P)
        self.ngen.zero_()
        self.out.zero_()
        self.cur.copy_(self.g0)
        self.done.zero_()
        self.rc.zero_()
        self.acc_log.fill_(-2)


def capture(fn, pool):
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        fn()
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    dist.barrier()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, pool=pool):
        fn()
    torch.cuda.synchronize()
    dist.barrier()
    return g


def ev():
    e = torch.cuda.Event(enable_timing=True)
    e.record()
    return e


def gmax_time(x):
    t = torch.tensor([x], device="cuda", dtype=torch.float64)
    dist.all_reduce(t, op=dist.ReduceOp.MAX)
    return t.item()


# ------------------------------------------------------------------------------------------------------- attention
def Attn(m, st, M, m0=0, draft=None, plan=None):
    """attention Step of one call site: draft None = the target (full bf16), else draft.step(M, m0, plan); the opt-in
    FlashInfer path (FI) takes the step over when its tune chose it (FI.make returns its handler, else None)."""
    a = (draft if draft is not None else FullAttention("ar", m, st)).step(M, m0, plan)
    a.fi = FI.make(_E(), a) if FI is not None else None
    return a


def time_attn(m, st, M, draft, plan, qkv, reps):
    """CUDA-graph timing of the attention of all layers for one plan (eager timing is launch-bound / noisy), ms,
    max over ranks"""
    a = Attn(m, st, M, 0, draft, plan)
    a.prep(st.length)
    f = lambda: [a(qkv, l) for l in range(NL)]  # noqa: E731
    f()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        f()
    g.replay()
    torch.cuda.synchronize()
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    ts = []
    for _ in range(reps):
        s.record()
        g.replay()
        g.replay()
        e.record()
        torch.cuda.synchronize()
        ts.append(s.elapsed_time(e) / 2)
    del g
    t = torch.tensor([statistics.median(ts)], device="cuda")
    dist.all_reduce(t, op=dist.ReduceOp.MAX)
    return t.item()


def tune_plan(m, st, M, draft, reps=5):
    """plan (splits / chunk per partial kernel) of the attention of one call site, at the current lengths = start of
    decode (within 1 % of the longest length of the run): the backend's tune() with the loop's CUDA-graph timer;
    the opt-in FlashInfer path has its own tuner (its scheduler, timed)."""
    if FI is not None and FI.handles(M, draft):  # opt-in --bf16_attn fi: FlashInfer's own scheduler, timed only
        return FI.tune_plan(_E(), m, st, M, draft, reps)
    be = draft if draft is not None else FullAttention("ar", m, st)
    qkv = torch.randn(st.B * M, (m.hq + 2 * m.hkv) * D, device="cuda").to(torch.bfloat16) * 0.1
    st.reset()  # lengths = prompt lengths; the appends below write rows >= P (scratch, rewritten by the decode)
    be.on_reset()
    return be.tune(M, lambda plan: time_attn(m, st, M, draft, plan, qkv, reps))


# ------------------------------------------------------------------------------------------------------ AR runner
def run_ar(m, st, reps, K=8):
    plan, tune = tune_plan(m, st, 1, None)
    if FI is not None and FI.is_fi(plan):  # opt-in --bf16_attn: FlashInfer AR step (per-replay host plans, 2 graphs)
        return FI.run_ar(_E(), m, st, reps, K, plan, tune)
    a = Attn(m, st, 1, 0, None, plan)
    B = st.B

    def step():
        a.prep(st.length)
        nxt = forward(m, st.cur, a)
        st.out.scatter_(1, st.ngen.clamp(max=st.cap - 1)[:, None], nxt[:, None])
        st.cur.copy_(nxt)
        st.length.add_(1)
        st.ngen.add_(1)

    def steps():
        for _ in range(K):
            step()
    st.reset()
    pool = torch.cuda.graph_pool_handle()
    g = capture(steps, pool)
    nrep = st.gen // K
    runs = []
    outs = None
    for rep in range(reps + 1):
        st.reset()
        torch.cuda.synchronize()
        dist.barrier()
        t0 = time.perf_counter()
        e0 = ev()
        for _ in range(nrep):
            g.replay()
        e1 = ev()
        torch.cuda.synchronize()
        wall = gmax_time(time.perf_counter() - t0)
        gpu = e0.elapsed_time(e1) / 1e3
        o = st.out[:, :st.gen].clone()
        if outs is None:
            outs = o
        assert torch.equal(o, outs), "AR outputs differ between reps"
        if rep > 0:
            runs.append({"wall_s": wall, "gpu_s": gpu, "tok_per_s": B * st.gen / wall})
    del g
    return {"plan": plan, "tune": tune, "runs": runs, "step_ms": statistics.median(r["wall_s"] for r in runs) / st.gen * 1e3}, outs


# ---------------------------------------------------------------------------------------------------- spec runner
def run_spec(m, st, draft, gamma, reps, modes=("static",)):
    """draft: a built specrq.attn backend. modes: 'static' (each row stops at gen, finished rows idle until the slowest
    row is done) and/or 'all_active' (MagicDec official accounting: no row is ever frozen; the batch stops when the
    LONGEST row has >= gen new tokens; throughput counts every token of every row). Both modes share plans, draft /
    verify / encode graphs; only the accept graph differs. Timed reps are interleaved (rep 0 of each mode = warm-up)."""
    B = st.B
    G1 = gamma + 1
    vplan, vtune = tune_plan(m, st, G1, None)
    dplan, dtune = tune_plan(m, st, 1, draft)
    dsteps = [Attn(m, st, 1, j, draft, dplan) for j in range(gamma)]
    va = Attn(m, st, G1, 0, None, vplan)
    dtok = torch.zeros(B, G1, dtype=torch.int64, device="cuda")
    targ = torch.zeros(B, G1, dtype=torch.int64, device="cuda")
    jj = torch.arange(G1, device="cuda")
    fi_d = FI.spec_planner(dsteps, st) if FI is not None else None  # opt-in: FlashInfer draft wrappers (re-planned)

    def draft_fn():
        dtok[:, 0].copy_(st.cur)
        for j in range(gamma):
            a = dsteps[j]
            a.prep(st.length)
            dtok[:, j + 1].copy_((DRAFT_FWD or forward)(m, dtok[:, j], a))

    def verify_fn():
        va.prep(st.length)
        targ.copy_(forward(m, dtok.reshape(-1), va).view(B, G1))

    def accept_fn(all_active=False):
        match = (dtok[:, 1:] == targ[:, :gamma]).to(torch.int64)
        acc = match.cumprod(1).sum(1)
        # all_active: every row is active every round (at round start all rows have ngen <= gen - 1, so writes stay
        # below gen + gamma < cap and cache positions below P + gen + gamma <= T)
        active = torch.ones_like(acc, dtype=torch.bool) if all_active else st.ngen < st.gen
        inc = torch.where(active, acc + 1, torch.zeros_like(acc))
        idx = (st.ngen[:, None] + jj[None]).clamp(max=st.cap - 1)
        mask = active[:, None] & (jj[None] <= acc[:, None])
        cur = st.out.gather(1, idx)
        st.out.scatter_(1, idx, torch.where(mask, targ, cur))
        st.acc_log.index_copy_(0, st.rc.clamp(max=st.acc_log.shape[0] - 1),
                               torch.where(active, acc, torch.full_like(acc, -1))[None])
        st.rc.add_(1)
        st.old_len.copy_(st.length)
        st.length.add_(inc.to(torch.int32))
        st.ngen.add_(inc)
        st.cur.copy_(torch.where(active, targ.gather(1, acc[:, None])[:, 0], st.cur))
        if all_active:
            st.done.copy_((st.ngen >= st.gen).any().to(torch.int32)[None])
        else:
            st.done.copy_((st.ngen >= st.gen).all().to(torch.int32)[None])

    def reset():
        st.reset()
        draft.on_reset()
    reset()
    pool = torch.cuda.graph_pool_handle()
    if fi_d is not None:
        fi_d.plan()
    g_d = capture(draft_fn, pool)
    reset()
    g_v = capture(verify_fn, pool)
    g_as = {mode: capture(lambda f=(mode == "all_active"): accept_fn(f), pool) for mode in modes}
    enc = draft.on_round(st, gamma)  # the draft's per-round maintenance (e.g. VQ encode of a completed block) or None
    g_e = capture(enc, pool) if enc is not None else None
    res = {mode: {"runs": [], "out": None, "log": None, "ngen": None} for mode in modes}
    for rep, mode in [(r_, md) for r_ in range(reps + 1) for md in modes]:
        g_a = g_as[mode]
        reset()
        torch.cuda.synchronize()
        dist.barrier()
        evs = []
        t0 = time.perf_counter()
        rounds = 0
        tplan = 0.0
        while True:
            if fi_d is not None:
                tplan += fi_d.plan()
            e0 = ev()
            g_d.replay()
            e1 = ev()
            g_v.replay()
            e2 = ev()
            g_a.replay()
            e3 = ev()
            if g_e is not None:
                g_e.replay()
            e4 = ev()
            evs.append((e0, e1, e2, e3, e4))
            rounds += 1
            if st.done.item() or rounds >= st.gen + 1:
                break
        torch.cuda.synchronize()
        wall = gmax_time(time.perf_counter() - t0)
        # rep-mismatch fix guard: the last draft / verify of a row wrote positions up to length + gamma (static mode:
        # frozen rows keep running draft + verify at their final length until the slowest row is done)
        mx = int(st.length.max().item()) + gamma
        if mx >= st.T:
            R_ = res[mode]
            R_.setdefault("cache_overflow", []).append({"rep": rep, "max_pos": mx, "T": st.T})
            log(f"  WARNING cache overflow: wrote position {mx} >= T={st.T} (rep {rep}, {mode})")
            assert LEGACY_T, "cache overflow with the fixed T"
        seg = [sum(a.elapsed_time(b) for a, b in ((x[i], x[i + 1]) for x in evs)) / 1e3 for i in range(4)]
        R = res[mode]
        ngen = st.ngen.clone()
        o = st.out[:, :st.gen].clone() if mode == "static" else st.out.clone()
        lg = st.acc_log[:rounds].clone()
        if R["out"] is None:
            R["out"], R["log"], R["ngen"] = o, lg, ngen
        if mode == "static":  # as before: the first gen tokens of every row are identical across reps
            if SOFT_REP and not torch.equal(o, R["out"]):  # v7 --soft_rep_check: record instead of abort
                dv = (o != R["out"])
                fd = torch.where(dv.any(1), dv.int().argmax(1), torch.full_like(ngen, -1))
                R.setdefault("rep_out_differs", []).append({"rep": rep, "first_div_per_row": fd.tolist()})
                log(f"  WARNING static spec output of rep {rep} differs from rep 0 (rows {int(dv.any(1).sum())})")
            else:
                assert torch.equal(o, R["out"]), "spec outputs differ between reps"
        elif SOFT_REP:
            n = torch.minimum(ngen, R["ngen"])
            ok = (torch.arange(o.shape[1], device=o.device)[None] >= n[:, None]) | (o == R["out"])
            if not bool(ok.all()):
                R.setdefault("rep_out_differs", []).append({"rep": rep, "rows": int((~ok).any(1).sum())})
                log(f"  WARNING all_active spec output of rep {rep} differs from rep 0 on the overlap")
        else:
            # all_active: tokens must agree on each row's overlap; per-row LENGTHS could differ between reps when a
            # draft kernel is not bit-deterministic (the VQ LUT kernel was, via a shared-memory float atomicAdd of the
            # q.mu term, until v6e2e; now a fixed-order reduction): 'rep_ngen_differs' records it
            n = torch.minimum(ngen, R["ngen"])
            ok = (torch.arange(o.shape[1], device=o.device)[None] >= n[:, None]) | (o == R["out"])
            assert bool(ok.all()), "spec outputs differ between reps on the overlap (all_active)"
        if rep > 0:
            ntok = B * st.gen if mode == "static" else int(ngen.sum().item())
            R["runs"].append({"wall_s": wall, "rounds": rounds, "tokens": ntok, "tok_per_s": ntok / wall,
                              "ngen": ngen.tolist(),
                              "draft_s": seg[0], "verify_s": seg[1], "accept_s": seg[2], "encode_s": seg[3],
                              "host_s": wall - sum(seg)})
            if fi_d is not None:  # host plan time of this rep (inside wall_s / host_s)
                R["runs"][-1]["fi_plan_s"] = tplan
    del g_d, g_v, g_as, g_a, g_e
    base = {"draft_plan": dplan, "draft_tune": dtune, "verify_plan": vplan, "verify_tune": vtune}
    if fi_d is not None:
        base["fi_draft"] = fi_d.record()
    for mode in modes:
        if "cache_overflow" in res[mode]:
            base.setdefault("cache_overflow", {})[mode] = res[mode]["cache_overflow"]
    if "static" in res:
        base["runs"] = res["static"]["runs"]
        if "rep_out_differs" in res["static"]:
            base["rep_out_differs"] = res["static"]["rep_out_differs"]
    if "all_active" in res:
        R = res["all_active"]
        ng = R["ngen"].tolist()
        base["all_active"] = {"runs": R["runs"], "ngen": ng, "total_tokens": sum(ng),
                              "tau": statistics.median(x["tokens"] / (B * x["rounds"]) for x in R["runs"]),
                              "rep_ngen_differs": any(x["ngen"] != ng for x in R["runs"]),
                              "out": [row[:n] for row, n in zip(R["out"].tolist(), ng)],
                              "acc_log": R["log"].tolist()}
        if "rep_out_differs" in R:
            base["all_active"]["rep_out_differs"] = R["rep_out_differs"]
    S = res.get("static") or res["all_active"]
    return base, S["out"][:, :st.gen], S["log"]
