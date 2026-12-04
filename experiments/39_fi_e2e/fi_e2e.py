"""E7 'fast path' bf16 baseline (opt-in, e2e_real --bf16_attn fi): FlashInfer 0.2.0.post2 decode attention, zero-copy on
our bf16 cache, for the M = 1 bf16 attention steps of the real e2e harness (experiments/26_magicvq/e2e_real.py):
  (a) AR target decode step     : keys [0, qpos] of every (seq, kv-head)
  (b) SnapKV draft step         : the per-(layer, seq, kv-head) selected positions + window [P - 32, qpos]
  (c) StreamingLLM draft step   : sinks [0, 16) + [P - W + 16, P - 32) + window [P - 32, qpos] (same index-list path)
  (d) compacted SnapKV draft step (snapkvc<W>, 2026-12-04): rows [0, qpos + coff] of the draft's contiguous buffer ckv
      (selected tokens + window + generated tokens), page 64 like the AR step
  (e) drafts that set fi_capable (E13 baselines, 2026-12-04):
      w4full : the draft reads the full target cache: its steps (d = None) take the AR path (a) as they are
      fp8kv  : (no bf16 window) rows [0, qpos] of the draft's e4m3 copy buf [NL, 2, B, Hkv, T, D], page 64,
               kv_data_type float8_e4m3fn; the new token's K / V are written as e4m3 and q gets the per-channel K scale
               folded in (specrq.attn.fp8kv.append8, one Triton kernel), the output is multiplied by the per-channel V
               scale after FlashInfer (one elementwise kernel)
Verify (M = gamma + 1), VQ / hyb drafts keep our kernels.

Layout (zero copy, = experiments/38_flashinfer_base 'bh<p>' views): one FlashInfer request per (seq, kv-head) with 1 kv
head and G = Hq / Hkv q heads; the layer's K (V) cache [B, Hkv, T, D] is viewed as HND pages [B*Hkv*T/p, 1, p, D].
  AR   : page p = 64 (T is a multiple of 64), request r = (b, h) reads pages r*T/64 + [0, ceil((qpos+1)/64)).
  Snap : page p = 1 + an index list (r*T + position), as bench.py's 'bh1 gather'.
  SnapC: page p = 64 over the draft's ckv[l] [B, Hkv, Tc, D] (Tc a multiple of 64): request r reads pages
         r*Tc/64 + [0, ceil((qpos + coff + 1)/64)); the new token's K / V go to row qpos + coff (RoPE at qpos).
BatchDecodeWithPagedKVCacheWrapper(use_tensor_cores=True, use_cuda_graph=True) = the fastest zero-copy variant of
results/E7/flashinfer_base_{4090,a100}.md (decode: bh64_tc; SnapKV gather: bh1_gather_tc).

RoPE: the cache holds post-RoPE K (append_kv). FlashInfer gets q already rotated and pre-scaled exactly as our kernel
computes it (fp32 RoPE at qpos with the llama3-scaled inv_freq of e2e_real, times D^-0.5 * log2(e), rounded to bf16)
with sm_scale = 1 / log2(e), so both kernels see the same bf16 q and work in the same exp2 domain (pos_encoding_mode
NONE; FlashInfer's own ROPE_LLAMA is not used). One Triton kernel (_append_q) writes the new token's K / V into the cache
(the arithmetic of e2e_kern._append, verified bit-equal in kcheck.py) and the rotated q.

CUDA graphs: FlashInfer's plan() is host-side and length-dependent. Every step position of a captured graph has its own
wrapper (own indptr / last-page / int-workspace buffers, cuda-graph mode: fixed padded grid, split-KV always on, so a
re-plan never changes the captured launch configuration - asserted: plan_info must stay identical). Before each replay
the host re-plans every wrapper of that graph for the lengths of that replay:
  AR    : lengths are known on the host (P + step); two graph instances alternate (double buffering), and a wrapper is
          re-planned only after the H2D copies of its previous plan have executed (CUDA event), so the host stays ahead.
  spec  : after each round the host reads the per-sequence lengths (one extra 4*B-byte D2H right after the round's
          done-flag sync) and re-plans the gamma draft wrappers; the GPU is idle during this (it waits for the
          acceptance anyway) -> real overhead, timed ('fi_plan' in the record) and inside the measured wall time.
The page-index lists are written on the device inside the graph at the start of each step (_fill_idx, all layers;
indptr read from the planned wrapper buffer); plan() itself receives an empty index list (it only copies it).
Our int32 cache positions, FlashInfer int32 indices.
"""
from __future__ import annotations

import math
import statistics
import sys
import time
import types

import numpy as np
import torch
import triton
import triton.language as tl

sys.modules.setdefault("flashinfer._kernels_sm90", types.ModuleType("flashinfer._kernels_sm90"))  # wheel bug, see 38
import flashinfer  # noqa: E402
from flashinfer.jit import has_prebuilt_ops  # noqa: E402
from flashinfer.utils import MaskMode, TensorLayout, _get_cache_alibi_slopes_buf  # noqa: E402

assert has_prebuilt_ops, "FlashInfer prebuilt (AOT) kernels not loaded"
assert flashinfer.__version__.startswith("0.2.0"), flashinfer.__version__  # run() internals below mirror 0.2.0

LOG2E = 1.4426950408889634
FWS_BYTES = 64 * 2 ** 20  # shared float workspace (split-KV partials; runs are sequential on one stream)
IWS_BYTES = 2 ** 20  # per-wrapper int workspace (FlashInfer default 8 MB; the plan needs a few KB here)
BLK = 1024
_FWS = {}
_IDX = {}
STATS = {"handlers": 0, "plans": 0}
FI_PLAN = ((0, 0), None)  # tune_plan result meaning "FlashInfer path" (Attn then has no bf16 split slots)
MODE = "fi"  # "fi": FlashInfer is a tune_plan candidate (chosen when faster incl. its serialized per-step host plan cost
#              for draft steps); "fi_force": always FlashInfer for the M = 1 AR / SnapKV / StreamingLLM attention
FP16_DRAFT = False  # set by e2e_real (--draft_fp16): draft Attn outputs are fp16 -> the FI path adds a bf16 -> fp16 cast


@triton.jit
def _append_q(QKV, KVC, QO, INVF, QPOS, OFF, sq_r, s_kv, s_b, s_h, s_t, qk_scale, HKV: tl.constexpr, HQ: tl.constexpr,
              G: tl.constexpr, D: tl.constexpr, HAS_OFF: tl.constexpr):
    """M = 1: program (b, h, kv): kv 0 / 1 = e2e_kern._append (same arithmetic), kv 2 = the G rotated, scaled q heads of
    kv-head h (= _bf_partial's q arithmetic) -> QO [B, HQ * D] bf16. HAS_OFF (compacted SnapKV): K / V stored at row
    QPOS[b] + OFF[b] (RoPE still at QPOS[b])."""
    r = tl.program_id(0)
    h = tl.program_id(1)
    kv = tl.program_id(2)
    b = r
    dd = tl.arange(0, D)
    if kv < 2:
        pos = tl.load(QPOS + b)
        src = QKV + r * sq_r + (HQ + kv * HKV + h) * D
        x = tl.load(src + dd).to(tl.float32)
        xp = tl.load(src + (dd + D // 2) % D).to(tl.float32)
        ang = pos.to(tl.float32) * tl.load(INVF + dd % (D // 2))
        isk = (kv == 0).to(tl.float32)
        sgn = tl.where(dd < D // 2, -1.0, 1.0)
        x = x * (isk * tl.cos(ang) + (1.0 - isk)) + isk * sgn * xp * tl.sin(ang)
        if HAS_OFF:
            pos = pos + tl.load(OFF + b)
        tl.store(KVC + kv * s_kv + b * s_b + h * s_h + pos * s_t + dd, x.to(tl.bfloat16))
    else:
        qpos = tl.load(QPOS + b)
        rm = tl.zeros([G], dtype=tl.int32)
        gg = tl.arange(0, G)
        qrow = QKV + r * sq_r + (h * G + gg)[:, None] * D
        q = tl.load(qrow + dd[None, :]).to(tl.float32)
        qp = tl.load(qrow + ((dd + D // 2) % D)[None, :]).to(tl.float32)
        f = tl.load(INVF + (dd % (D // 2)))
        qang = (qpos + rm).to(tl.float32)[:, None] * f[None, :]
        qsgn = tl.where(dd < D // 2, -1.0, 1.0)
        qr = ((q * tl.cos(qang) + qsgn[None, :] * qp * tl.sin(qang)) * qk_scale).to(tl.bfloat16)
        tl.store(QO + (b * HQ + h * G + gg)[:, None] * D + dd[None, :], qr)


@triton.jit
def _fill_idx(INDPTR, SEL, NSEL, LO, OUT, s_sel_l, s_sel_r, s_nsel_l, s_out_l, TPG, HKV: tl.constexpr,
              BLK: tl.constexpr, HAS_SEL: tl.constexpr):
    """page index list of request r = (b, h) at OUT[l, indptr[r] + i]: r * TPG + (i < nsel ? SEL[l, r, i] : LO[b] + i -
    nsel) (HAS_SEL) or r * TPG + i (contiguous pages); count = indptr[r + 1] - indptr[r] (planned buffer)."""
    l = tl.program_id(0)
    r = tl.program_id(1)
    c = tl.program_id(2)
    b = r // HKV
    st = tl.load(INDPTR + r)
    cnt = tl.load(INDPTR + r + 1) - st
    i = c * BLK + tl.arange(0, BLK)
    msk = i < cnt
    if HAS_SEL:
        ns = tl.load(NSEL + l * s_nsel_l + r)
        lo = tl.load(LO + b)
        sel = tl.load(SEL + l * s_sel_l + r * s_sel_r + i, mask=msk & (i < ns), other=0)
        v = tl.where(i < ns, sel, lo + i - ns)
    else:
        v = i
    tl.store(OUT + l * s_out_l + st + i, r * TPG + v, mask=msk)


def fws(dev):
    if dev not in _FWS:
        _FWS[dev] = torch.empty(FWS_BYTES, dtype=torch.uint8, device=dev)
    return _FWS[dev]


def handles(M, draft):
    return M == 1 and (draft is None or draft.kind == "snapkv" or bool(getattr(draft, "fi_capable", False)))


def is_fi(plan):
    return plan[0][0] == 0


class Handler:
    """FlashInfer path of one e2e_real.Attn object (one step position of a graph)."""

    def __init__(self, E, a):
        self.E, self.a = E, a
        m, st, d = a.m, a.st, a.d
        B, hkv, G = st.B, m.hkv, m.G
        self.B, self.hkv, self.G, self.R = B, hkv, G, B * hkv
        self.ar = d is None
        self.fp8 = (not self.ar) and getattr(d, "kind", None) == "fp8kv"  # fp8kv (R = 0): e4m3 copy d.buf, rows [0, qpos]
        assert not self.fp8 or d.R == 0, "FlashInfer path: fp8kv without a bf16 window only"
        self.compact = (not self.ar) and bool(getattr(d, "compact", False))  # snapkvc<W>: contiguous buffer d.ckv
        self.page = 64 if (self.ar or self.compact or self.fp8) else 1
        T = st.T
        assert T % 64 == 0
        dev = st.tc.device
        if self.ar or self.fp8:
            self.cap_r, nli = (T if self.ar else d.T8) // 64, 1
            self.nsel_b = [0] * B
        else:
            # one nidx per sequence (= min(W - 32, P - 32) for SnapKV, W - 32 for StreamingLLM), the same in every layer
            # and kv-head (checked); the window part grows with qpos
            nid = d.nidx.view(E.NL, B, hkv)
            assert bool((nid == nid[:1, :, :1]).all()), "nidx differs across layers / kv-heads"
            self.nsel_b = nid[0, :, 0].tolist()
            if self.compact:  # same pages in every layer (contiguous rows of ckv[l])
                assert d.Tc % 64 == 0
                self.cap_r, nli = d.Tc // 64, 1
            else:
                self.cap_r, nli = d.idx.shape[-1] + (T - min(st.P_list) + E.WIN), E.NL
        key = (dev, nli, self.R * self.cap_r)  # shared by all handlers of this shape: steps run sequentially
        if key not in _IDX:
            _IDX[key] = torch.zeros(nli, self.R * self.cap_r, dtype=torch.int32, device=dev)
        self.idx = _IDX[key]
        self.nli = nli
        self.indptr_d = torch.zeros(self.R + 1, dtype=torch.int32, device=dev)
        self.last_d = torch.zeros(self.R, dtype=torch.int32, device=dev)
        self.indptr_h = torch.zeros(self.R + 1, dtype=torch.int32).pin_memory()
        self.last_h = torch.zeros(self.R, dtype=torch.int32).pin_memory()
        self.indptr_np, self.last_np = self.indptr_h.numpy(), self.last_h.numpy()
        self.empty = torch.empty(0, dtype=torch.int32, device=dev)
        w = flashinfer.BatchDecodeWithPagedKVCacheWrapper(
            fws(dev), "HND", use_cuda_graph=True, use_tensor_cores=True, paged_kv_indptr_buffer=self.indptr_d,
            paged_kv_indices_buffer=self.idx[0], paged_kv_last_page_len_buffer=self.last_d)
        w.reset_workspace_buffer(fws(dev), torch.empty(IWS_BYTES, dtype=torch.uint8, device=dev))
        self.w = w
        self.q = torch.empty(B, m.hq * E.D, dtype=torch.bfloat16, device=dev)
        self.o = torch.empty(B, m.hq * E.D, dtype=torch.bfloat16, device=dev)
        self.alibi = _get_cache_alibi_slopes_buf(G, dev)
        self.Pm32 = np.asarray([P - E.WIN for P in st.P_list], dtype=np.int64)
        self.nsel_np = np.asarray(self.nsel_b, dtype=np.int64)
        self.plan_info = None
        self.ev = None
        self.plan_s = []
        self.wait_s = 0.0
        self.qpos_planned = None
        STATS["handlers"] += 1

    # --------------------------------------------------------------------------------------------------- host side
    def plan(self, qpos):
        """qpos: per-sequence query position (host ints) of this step (the new token's K / V is at qpos).
        -> host seconds of the plan itself; the wait for the previous plan's H2D copies (double-buffered AR: the host is
        ahead of the GPU) is accumulated separately in self.wait_s."""
        t0 = time.perf_counter()
        q = np.asarray(qpos, dtype=np.int64)
        if self.ar or self.compact or self.fp8:
            cnt = q + 1 if (self.ar or self.fp8) else self.nsel_np + (q + 1 - self.Pm32)  # compact: rows [0, qpos + coff]
            npg = (cnt + 63) // 64
            last = cnt - 64 * (npg - 1)
        else:
            npg = self.nsel_np + (q + 1 - self.Pm32)
            last = np.ones_like(npg)
        assert int(npg.max()) <= self.cap_r, (npg, self.cap_r)
        if self.ev is not None:  # the H2D copies of the previous plan read the pinned buffers we overwrite now
            tw = time.perf_counter()
            self.ev.synchronize()
            tw = time.perf_counter() - tw
            self.wait_s += tw
            t0 += tw
        np.cumsum(np.repeat(npg, self.hkv), out=self.indptr_np[1:])
        self.last_np[:] = np.repeat(last, self.hkv)
        self.w.plan(self.indptr_h, self.empty, self.last_h, self.G, 1, self.E.D, self.page, q_data_type=torch.bfloat16,
                    kv_data_type=torch.float8_e4m3fn if self.fp8 else torch.bfloat16, sm_scale=1.0 / LOG2E,
                    non_blocking=True)
        if self.plan_info is None:
            self.plan_info = list(self.w._plan_info)
        else:
            assert list(self.w._plan_info) == self.plan_info, ("FlashInfer plan_info changed: captured launch is stale",
                                                                self.plan_info, list(self.w._plan_info))
        self.ev = torch.cuda.Event()
        self.ev.record()
        self.qpos_planned = q
        dt = time.perf_counter() - t0
        self.plan_s.append(dt)
        STATS["plans"] += 1
        return dt

    # ---------------------------------------------------------------------------------------------- device side
    def prep(self):
        """in graph, after Attn.prep set qpos: page index lists of this step (all layers)."""
        d, st = self.a.d, self.a.st
        grid = (self.nli, self.R, triton.cdiv(self.cap_r, BLK))
        if self.ar or self.compact or self.fp8:
            _fill_idx[grid](self.indptr_d, self.indptr_d, self.indptr_d, self.indptr_d, self.idx, 0, 0, 0,
                            self.idx.stride(0), (st.T if self.ar else (d.T8 if self.fp8 else d.Tc)) // 64, HKV=self.hkv,
                            BLK=BLK, HAS_SEL=False, num_warps=4)
        else:
            _fill_idx[grid](self.indptr_d, d.idx, d.nidx, st.Pm32, self.idx, d.idx.stride(0), d.idx.stride(2),
                            d.nidx.stride(0), self.idx.stride(0), st.T, HKV=self.hkv, BLK=BLK, HAS_SEL=True,
                            num_warps=4)

    def __call__(self, qkv, l):
        a, E, m = self.a, self.E, self.a.m
        assert a.M == 1
        if self.fp8:
            return self._call_fp8(qkv, l)
        tcl = a.d.ckv[l] if self.compact else a.st.tc[l]
        _append_q[(qkv.shape[0], self.hkv, 3)](qkv, tcl, self.q, m.inv, a.qpos, a.d.coff if self.compact else a.qpos,
                                              qkv.stride(0), tcl.stride(0),
                                              tcl.stride(1), tcl.stride(2), tcl.stride(3), E.D ** -0.5 * LOG2E,
                                              HKV=self.hkv, HQ=m.hq, G=self.G, D=E.D, HAS_OFF=self.compact, num_warps=1)
        p, D = self.page, E.D
        k = tcl[0].view(-1, 1, p, D)
        v = tcl[1].view(-1, 1, p, D)
        out = a.out if a.out.dtype == torch.bfloat16 else self.o
        w = self.w
        w._cached_module.paged_run(
            w._float_workspace_buffer, w._int_workspace_buffer, w._plan_info, self.q.view(self.R, self.G, D), k, v,
            w._qo_indptr_buf, self.indptr_d, self.idx[l if self.nli > 1 else 0], self.last_d,
            out.view(self.R, self.G, D), None, MaskMode.NON_CAUSAL.value, TensorLayout["HND"].value, -1, None, None,
            self.alibi, 0.0, 1.0 / LOG2E, 1.0, 1e4)
        if out is not a.out:  # fp16 draft (--draft_fp16): the o-proj Marlin input buffer
            a.out.copy_(out)
        return a.out


    def _call_fp8(self, qkv, l):
        """fp8kv: e4m3 K / V of the new token into d.buf[l] at qpos, q with the K scale folded in (append8), FlashInfer
        fp8 decode over buf rows [0, qpos] (page 64), output times the V scale"""
        from specrq.attn import fp8kv as F8
        a, E, m, d = self.a, self.E, self.a.m, self.a.d
        F8.append8(qkv, d.buf[l], d.sc[l], m.inv, a.qpos, 1, m.hq, qo=self.q, qk_scale=E.D ** -0.5 * LOG2E)
        p, D = self.page, E.D
        k = d.buf[l, 0].view(torch.float8_e4m3fn).view(-1, 1, p, D)
        v = d.buf[l, 1].view(torch.float8_e4m3fn).view(-1, 1, p, D)
        out = a.out if a.out.dtype == torch.bfloat16 else self.o
        w = self.w
        w._cached_module.paged_run(
            w._float_workspace_buffer, w._int_workspace_buffer, w._plan_info, self.q.view(self.R, self.G, D), k, v,
            w._qo_indptr_buf, self.indptr_d, self.idx[0], self.last_d,
            out.view(self.R, self.G, D), None, MaskMode.NON_CAUSAL.value, TensorLayout["HND"].value, -1, None, None,
            self.alibi, 0.0, 1.0 / LOG2E, 1.0, 1e4)
        out.view(self.R, self.G, D).mul_(d.sc[l, 1].view(self.R, 1, D))
        if out is not a.out:
            a.out.copy_(out)
        return a.out


def make(E, a):
    return Handler(E, a) if handles(a.M, a.d) and is_fi(a.plan) else None


# ------------------------------------------------------------------------------------------------------ tune_plan
def tune_plan(E, m, st, M, draft, reps=5):
    """FlashInfer as a tune_plan candidate: CUDA-graph time of the FI attention of all layers at the start of decode
    (page-index fill + append/q-RoPE + FlashInfer run + merge, + the bf16 -> fp16 output cast of an fp16 draft; plan
    before capture), plus for draft steps the median host plan time of one step (serialized: the GPU waits for it each
    round; the AR plans overlap the GPU via double buffering, so 0 there) -> t_fi. Then our own tune_plan (incl. the
    --bf16_wave_chunks candidates) -> t_ours. MODE 'fi': the faster wins; 'fi_force': FlashInfer."""
    t_fi, info_fi = _tune_fi(E, m, st, M, draft, reps)
    t_eff = t_fi + (0.0 if draft is None else 1e3 * statistics.median(info_fi["plan_s"]))
    t = torch.tensor([t_eff], device="cuda")
    E.dist.all_reduce(t, op=E.dist.ReduceOp.MAX)
    t_eff = t.item()
    sel = {"mode": MODE, "fi_attn_ms": t_fi, "fi_eff_ms": t_eff, "fi_plan_ms_median": 1e3 * statistics.median(info_fi["plan_s"])}
    if MODE == "fi_force":
        return FI_PLAN, {"attn_ms": t_fi, "candidates": {"fi": t_fi}, "fi": info_fi, "fi_select": dict(sel, chosen="fi")}
    saved = E.FI
    E.FI = None
    try:
        plan_o, info_o = E.tune_plan(m, st, M, draft, reps)
    finally:
        E.FI = saved
    sel["ours_attn_ms"], sel["ours_plan"] = info_o["attn_ms"], plan_o
    info = dict(info_o)
    info["candidates"] = dict(info_o["candidates"], fi=t_fi)
    if t_eff < info_o["attn_ms"]:
        sel["chosen"] = "fi"
        info.update(attn_ms=t_fi, fi=info_fi, fi_select=sel)
        return FI_PLAN, info
    sel["chosen"] = "ours"
    info["fi_select"] = sel
    return plan_o, info


def _tune_fi(E, m, st, M, draft, reps):
    plan = FI_PLAN
    qkv = torch.randn(st.B * M, (m.hq + 2 * m.hkv) * E.D, device="cuda").to(torch.bfloat16) * 0.1
    st.reset()
    a = E.Attn(m, st, M, 0, draft, plan)
    if draft is not None and FP16_DRAFT:  # as e2e_fuse.att16 does for the fp16 draft: fp16 output buffer (+ cast)
        a.out = torch.empty(a.out.shape, dtype=torch.float16, device=a.out.device)
    for _ in range(5):  # host plan cost samples (the first one includes one-time setup)
        a.fi.plan(st.P_list)

    def f():
        a.prep(st.length)
        for l in range(E.NL):
            a(qkv, l)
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
    E.dist.all_reduce(t, op=E.dist.ReduceOp.MAX)
    info = {"page": a.fi.page, "compact": a.fi.compact, "plan_info": a.fi.plan_info, "plan_s": a.fi.plan_s[1:],
            "kind": "ar" if draft is None else draft.name, "fp16_out_cast": a.out.dtype == torch.float16}
    return t.item(), info


# ------------------------------------------------------------------------------------------------------------ AR
def run_ar(E, m, st, reps, K, plan, tune):
    """= e2e_real.run_ar with the FlashInfer AR step (tune_plan chose FI): K-step graphs, one Attn (wrapper) per step
    position, two graph instances alternating (double buffering), all K wrappers of a graph re-planned on the host
    before its replay."""
    B = st.B
    sets = [[E.Attn(m, st, 1, 0, None, plan) for _ in range(K)] for _ in range(2)]
    P = list(st.P_list)

    def mk(aa):
        def steps():
            for a in aa:
                a.prep(st.length)
                nxt = E.forward(m, st.cur, a)
                st.out.scatter_(1, st.ngen.clamp(max=st.cap - 1)[:, None], nxt[:, None])
                st.cur.copy_(nxt)
                st.length.add_(1)
                st.ngen.add_(1)
        return steps

    def plan_set(s, i):  # wrappers of set s for replay index i (lengths P + i*K + k)
        dt = 0.0
        for k, a in enumerate(sets[s]):
            dt += a.fi.plan([p + i * K + k for p in P])
        return dt
    pool = torch.cuda.graph_pool_handle()
    gs = []
    for s in range(2):
        st.reset()
        plan_set(s, 0)  # capture's eager warm-up runs at lengths P
        gs.append(E.capture(mk(sets[s]), pool))
    nrep = st.gen // K
    runs = []
    outs = None
    for rep in range(reps + 1):
        st.reset()
        torch.cuda.synchronize()
        E.dist.barrier()
        t0 = time.perf_counter()
        e0 = E.ev()
        tplan = 0.0
        w0 = sum(a.fi.wait_s for s_ in sets for a in s_)
        for i in range(nrep):
            tplan += plan_set(i % 2, i)
            gs[i % 2].replay()
        e1 = E.ev()
        torch.cuda.synchronize()
        wall = E.gmax_time(time.perf_counter() - t0)
        gpu = e0.elapsed_time(e1) / 1e3
        o = st.out[:, :st.gen].clone()
        if outs is None:
            outs = o
        assert torch.equal(o, outs), "AR outputs differ between reps"
        if rep > 0:
            runs.append({"wall_s": wall, "gpu_s": gpu, "tok_per_s": B * st.gen / wall, "fi_plan_s": tplan,
                         "fi_wait_s": sum(a.fi.wait_s for s_ in sets for a in s_) - w0, "fi_plans": nrep * K})
    del gs
    return {"plan": plan, "tune": tune, "runs": runs, "fi": {"double_buffered": True, "K": K},
            "step_ms": statistics.median(r["wall_s"] for r in runs) / st.gen * 1e3}, outs


# --------------------------------------------------------------------------------------------------- spec rounds
class SpecPlanner:
    """re-plans the gamma draft wrappers of run_spec before every draft-graph replay (host lengths after the sync)."""

    def __init__(self, dsteps, st):
        self.dsteps, self.st = dsteps, st

    def plan(self):
        """-> host seconds (length read + gamma plans)"""
        t0 = time.perf_counter()
        L = self.st.length.tolist()  # GPU idle here (done-flag sync of the previous round / reset + sync)
        for j, a in enumerate(self.dsteps):
            a.fi.plan([x + j for x in L])
        return time.perf_counter() - t0

    def record(self):
        return {"gamma_wrappers": len(self.dsteps), "plan_info": self.dsteps[0].fi.plan_info,
                "page": self.dsteps[0].fi.page}


def spec_planner(dsteps, st):
    return SpecPlanner(dsteps, st) if dsteps and getattr(dsteps[0], "fi", None) is not None else None


def info():
    return {"flashinfer": flashinfer.__version__, "api": "BatchDecodeWithPagedKVCacheWrapper(use_tensor_cores=True, "
            "use_cuda_graph=True), paged_run called directly with our output buffer", "layout": "HND zero-copy views: "
            "AR page 64 (bh64_tc), SnapKV / StreamingLLM page 1 + index list (bh1_gather_tc), compacted SnapKV "
            "(snapkvc) page 64 over the draft's contiguous buffer; w4full = the AR path; fp8kv page 64 over its e4m3 "
            "copy (kv_data_type float8_e4m3fn, K scale folded into q, V scale on the output)",
            "q": "rotated + pre-scaled by D^-0.5*log2e (bf16, = our kernel), sm_scale 1/log2e",
            "float_ws_MB": FWS_BYTES / 2 ** 20, "int_ws_MB": IWS_BYTES / 2 ** 20, "stats": dict(STATS)}
