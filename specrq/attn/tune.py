"""Plan tuning of the attention partial kernels (from experiments/26_magicvq/e2e_real.py tune_plan, step 2b).

A plan is ((bf16 splits, chunk), (vq splits, chunk) or None). The loop supplies timeit(plan) -> ms (CUDA-graph time of
the attention of all layers at the start of decode); a backend chooses candidates and calls search().
Opt-in flags (set by the e2e driver):
  BF_WAVE   --bf16_wave_chunks: also one / two-wave and wider bf16 split candidates
  VQ_WAVE   --vq_wave_chunks: also VQ (splits, chunk) whose grid fills 1 / 2 waves (kernel occupancy)
"""
from __future__ import annotations

import torch

from specrq.kvq.kernels import split_plan

from . import kern as EK

BF_WAVE = False
VQ_WAVE = False
BF_TARGETS = (128, 256, 512, 1024, 2048)  # program-count targets of the bf16 split candidates
VQ_CHUNKS = (1024, 2048, 4096, 8192)


def bf_candidates(B, hkv, nb):
    return sorted({split_plan(B, hkv, nb, 64, tp) for tp in BF_TARGETS})


def search(bf_c, vq_c, v0, timeit, res, has_vq):
    """bf16 part first with a middle VQ candidate v0, then the VQ part with the best bf16 plan -> (ms, plan)"""
    best = None
    for bp in bf_c:
        t = timeit((bp, v0))
        res[f"bf{bp}"] = t
        if best is None or t < best[0]:
            best = (t, (bp, v0))
    if has_vq:
        for vp in vq_c:
            if vp == v0:
                continue
            t = timeit((best[1][0], vp))
            res[f"vq{vp}"] = t
            if t < best[0]:
                best = (t, (best[1][0], vp))
    return best


def generic(be, B, hkv, nb, nvq, timeit):
    """splits / chunk per partial kernel: fastest of a few program-count targets (the former e2e_real.tune_plan)"""
    res = {}
    bf_c = bf_candidates(B, hkv, nb)
    bfw = bf_wave_candidates(B, hkv, nb) if BF_WAVE else None
    if bfw:  # opt-in: extra bf16 (splits, chunk) candidates
        bf_c = sorted(set(bf_c) | set(bfw["cands"]))
    vq_c = sorted({(-(-nvq // ch), ch) for ch in VQ_CHUNKS}) if nvq else [None]
    v0 = vq_c[len(vq_c) // 2] if nvq else None
    wave = wave_candidates(be, B, hkv, nvq) if (nvq and VQ_WAVE) else None
    if wave:  # opt-in: extra VQ candidates (v0, the bf16-phase VQ plan, is unchanged)
        vq_c = sorted(set(vq_c) | set(wave["cands"]))
    best = search(bf_c, vq_c, v0, timeit, res, bool(nvq))
    if bfw:
        bfw["chosen"] = best[1][0]
    if wave:
        wave["chosen"] = best[1][1]
        out = {"attn_ms": best[0], "candidates": res, "vq_wave": wave}
        if bfw:
            out["bf_wave"] = bfw
        return best[1], out
    if bfw:
        return best[1], {"attn_ms": best[0], "candidates": res, "bf_wave": bfw}
    return best[1], {"attn_ms": best[0], "candidates": res}


def bf_wave_candidates(B, hkv, nb):
    """--bf16_wave_chunks: bf16 split counts s whose grid B * Hkv * s is about w whole waves of the SMs (w = 1, 2, 3, 4,
    6, 8: one / two waves at 1..4 resident programs per SM; floor and ceil), plus the wide chunks s = 1, 2, 3; chunk =
    ceil(nb / s) rounded up to 64 (the _bf_partial tile)."""
    sms = torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count
    ss = {1, 2, 3}
    for w in (1, 2, 3, 4, 6, 8):
        ss |= {max(1, (w * sms) // (B * hkv)), max(1, -(-(w * sms) // (B * hkv)))}
    cands = set()
    for sp in ss:
        ch = -(-(-(-nb // sp)) // 64) * 64
        cands.add((-(-nb // ch), ch))
    return {"sms": sms, "B_x_Hkv": B * hkv, "nb": nb, "splits_tried": sorted(ss), "cands": sorted(cands)}


def wave_candidates(draft, B, hkv, nvq):
    """--vq_wave_chunks: VQ splits s with B * Hkv * s <= w * SMs * blocks_per_sm (w = 1, 2 waves; largest such s),
    chunk = ceil(nvq / s) rounded up to 64 tokens, for the occupancy of every VQ kernel this draft launches
    (per-layer mix: KST 1 and 2; token mix: both ranges). Original lut_rag kernel: occupancy unknown -> 1 assumed."""
    mix = getattr(draft, "mix", None)
    ksts = {1, 2} if (mix and mix[0] == "tok") else set(getattr(draft, "kst_l", None) or [draft.kst])
    sms = torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count
    info = {"sms": sms, "B_x_Hkv": B * hkv, "nvq": nvq, "bps": {}, "kernel": {}, "cands": []}
    for k in sorted(ksts):
        bps = EK.vq_blocks_per_sm(k)
        info["bps"][k] = bps
        info["kernel"][k] = EK.vq_kernel_name(k)
        for w in (1, 2):
            s = max(1, (w * sms * (bps or 1)) // (B * hkv))
            ch = -(-(-(-nvq // s)) // 64) * 64
            info["cands"].append((-(-nvq // ch), ch))
    info["cands"] = sorted(set(info["cands"]))
    return info
