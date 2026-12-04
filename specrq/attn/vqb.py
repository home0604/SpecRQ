"""The reported VQ KV draft ('vqb') as an attention backend (restructure step 2b; moved from
experiments/26_magicvq/e2e_vqb.py VQBDraft / VQBAttn / encoders / kernel build / selftest).

Config name  vqp<tag>b128kvL<k>+r<R>   (= the tau draft vqp<tag>b128kvL<k>+r<R>@w4 of experiments/44_vq_pos/bmu_tau.py
with E44_BMU="<tag>:128:KV"; k = the stage prefix read, 1 or 2):
  format   template from the codebook file (Fmt): d 4 or 8, the first k stages of its sizes (each K <= 256, a second
           stage K2 <= K: greedy residual), post-RoPE K and V (HF layout), per (layer, K / V, kv-head, stage) one K_s x d
           codebook shared by the 128 / d sub-vectors of a head; channel scale sd (static, from the codebook file) and a
           128-token BLOCK MEAN m_b per (layer, K / V, kv-head, block, channel): codes = greedy residual argmin of
           (x - m_b) / sd, decode (sum_s c_s + m_b / sd) sd. Block 0's mean leaves out the 16 sinks (bmu_tau.block_means
           skip = 16). Template names (vqgen_key.tpl_name): d4K256 (P12, h4o4), d4K128 (P13), d4K64 (P6), d8K256 (P0),
           d8K256x2 (R2 at k 2), d8K256+K16 (P7), d8K256+K64 (P11).
           Codebook file: <paths.cb_dir>/cb_d8K256x2_post_cn_<tag>.pt, else cb_<tag>.pt (as bmu_tau).
  storage  codes [L, 2, S, B*Hkv, Tc, 128 / d] uint8 (S = k stage planes, the vqgen_l4 plane layout, Tc = T rounded up
           to 128; one byte per code whatever K), block means m_b / sd [L, 2, B*Hkv, Tc / 128, 128] fp16, tables fp16
           [L, 2, Hkv, (K1 + K2) d] (stage 2 right after stage 1's entries, vqgen_l4 LK2 layout), sd / (mu / sd) fp32.
  encode   build() ('compress'): every complete 128-token block of the prompt [0, 128 floor(P / 128)) -> one fused
           launch (block mean + standardise + fp32 argmin of |c|^2 - 2 r.c per stage as specrq.vq.encode_stages, lowest
           index on ties; x is standardised with the STORED fp16 block mean, i.e. the mean the attention kernel decodes
           with). Implementation ENC["impl"] (env VQB_ENC, default kernel.encoder): cuda = csrc/vqb_enc.cu for d4K256
           (unchanged P12 path) and csrc/vqb_encg.cu (generic d 4 / 8, K <= 256, 1 / 2 stages) for every other
           template; cudag = vqb_encg.cu for every template (incl. d4K256); v2 (Triton _vqb_enc2) and v1 (the first
           Triton pair; 255 regs + spills, ~20x slower): d4K256 only. on_round() ('encode', per round, in
           the round's encode graph): the block that became complete (verified length crossed a multiple of 128; at
           most one per round since gamma + 1 <= 128). cend[b] = 128 floor(verified length / 128) = end of the coded
           region.
  attention (draft step, query position qpos): bf16 sinks [0, 16) + bf16 window [vhi, qpos] from the target cache
           (kern.bf_partial with the sink index list) and the VQ kernel over [16, vhi) with vhi = min(qpos + 1 - R,
           cend): csrc/vqgen_l4.cuh with the RG field (per sequence device-side query position / range, partials into
           the shared workspace slots), one LSE combine (kern.combine). CUDA-graph safe (all lengths on device).
  vs tau   tau (teacher-forced fake quant) reads VQ for every position <= qpos - R, with block means over whole blocks
           including teacher-forced tokens of the block that are not yet verified in a real decode. Here a block is
           coded only once all its tokens are verified, so positions in [cend, qpos - R] (at most gamma - 1 of them,
           only in some rounds) are read bf16 instead of VQ; every coded block's mean is the full-block mean as in tau.
Kernel config (key_for): an l4 key (FC forced 0, PS must be 0, E0 must be 1; RG 1 added) whose D / LK / S / LK2 match
the template: OPT_TPL[<template>] (driver --vqb_key <template>=KEY), else OPT["key"] (--vqb_key KEY) if it matches the
template, else default_key(template, device): the device key of configs/defaults.toml kernel.sm_<cc> (d4K256; other
devices: the sm_89 key) with D / LK / S / LK2 of the template and RK = RV = 128 / entry bytes (AG2), or AG 0 with RK = RV
halved until the smem fits the device (LIM_SMEM). Split count: tuned among OPT["splits"] (kernel.splits), chunk = range
/ splits rounded up to 16 SUB NW tokens. OPT["splits_mode"] (kernel.splits_mode, default "wave" since 2026-12-04; driver
--vqb_splits wave / pow2) "wave": also the wave-based splits of vq_wave_splits (grid B Hkv s about w x SMs x b blocks, w 1..4, b 1..resident blocks per
SM, floor and ceil, plus 1 / 2 / 3, at most 64); the default ("pow2") tries OPT["splits"] only.
Build: torch extensions under paths.vqb_build (CUDA_HOME = $VQB_CUDA_HOME, else the first existing of host.cuda_home and
kernel.cuda_home_search; MAX_JOBS = $L4_JOBS or host.compile_jobs); rank 0 first. selftest(): the kernel path vs an
fp32 reference of the same codes on synthetic ragged data (the e2e driver runs it before the model loads).
"""
from __future__ import annotations

import hashlib
import math
import os
import re
from pathlib import Path

import torch
import triton
import triton.language as tl

from specrq import paths as SP
from specrq.vq import format as VF

from . import kern as EK
from . import tune as T
from . import vqgen_key as VK
from .base import D, NL, SINKS, AttentionBackend, Step, tbytes

CSRC = Path(__file__).resolve().parent / "csrc"
CFGM = SP.cfg_module()  # tools/cfg.py
CFG = CFGM.load()
CFG_HASH = CFGM.cfg_hash(CFG)
BLK = 128
# per-arch default kernel configs (l4 keys; FC forced 0, RG 1 added): configs/defaults.toml [kernel.sm_90] (H200 e11px
# best, results/E11/c1l4/l4px.json: e11ax AG2 schedule + ACC16) and [kernel.sm_89] (RTX 4090: the H200 schedule with
# NW 8, smem 98,336 B <= 99 KB; the 4090 e11ax best (ax4090) is OC2 RK4 below)
KEYS = {tuple(v["cc"]): v["key"] for k, v in CFG["kernel"].items() if k.startswith("sm_")}
KEY_4090_AX = "D4_LK8_S1_NW8_STG2_SUB2_RK4_RV4_MB128_LD0_LZ1_JS1_IL0_A320_TF1_QP1_RS1_PS0_FC0_SC1_E01_OC2"
OPT = {"key": None, "splits": list(CFG["kernel"]["splits"]),
       "splits_mode": CFG["kernel"].get("splits_mode", "pow2")}  # "wave" (default config) | "pow2": see the module doc
SELFTEST = {}  # last selftest() record, or {"<tag>:L<k>": record} per template (set by the driver; copied into the tune record)
parse_key, rg_cfg, rg_key = VK.parse_key, VK.rg_cfg, VK.rg_key
OPT_TPL = {}  # template name (VK.tpl_name) -> l4 key; wins over OPT["key"] / default_key for that template
OPT_TAG = {}  # opt-in (E13 policy run, 2026-12-04): codebook tag -> l4 key ('--vqb_key @<tag>=KEY'); wins over OPT_TPL, so
#               two configs of one template (different tags, e.g. a symlinked codebook) can run different keys in one process
LIM_SMEM = {(9, 0): 227 * 1024, (8, 9): 99 * 1024, (8, 0): 163 * 1024}  # per-block smem opt-in (l4.py LIM)
NAME_RE = re.compile(r"vqp([a-z0-9_]+?)b128kvL([12])\+r(\d+)")  # vqp<tag>b128kvL<k>+r<R>


def parse_name(name):
    """config name -> (tag, k, R), or None"""
    m = NAME_RE.fullmatch(name)
    return (m.group(1), int(m.group(2)), int(m.group(3))) if m else None


def default_key(d, sizes, cc):
    """default l4 key of a template on device cc (module doc 'Kernel config'); d4K256 -> the device key unchanged"""
    base = KEYS.get(tuple(cc)) or KEYS[(8, 9)]
    c = parse_key(base)
    lk = int(math.log2(sizes[0]))
    lk2 = int(math.log2(sizes[1])) if len(sizes) == 2 and sizes[1] != sizes[0] else 0
    c.update(D=d, LK=lk, S=len(sizes), LK2=lk2)
    lim = LIM_SMEM.get(tuple(cc), 99 * 1024)
    if c.get("AG", 0) == 2:
        c["RK"] = c["RV"] = 128 // VK.ebytes(c)
        if VK.smem(c) > lim:
            c["AG"], c["KL"] = 0, 0
    while VK.smem(c) > lim and c["RK"] > 1:
        c["RK"] = max(c["RK"] // 2, 1)
        c["RV"] = max(c["RV"] // 2, 1)
    assert VK.smem(c) <= lim, (c, VK.smem(c), lim)
    return VK.key(c)


def key_for(tpl, d, sizes, cc, tag=None):
    """(key, source) of a template: OPT_TAG[tag], else OPT_TPL, else OPT["key"] if it matches the template, else
    default_key"""
    if tag is not None and tag in OPT_TAG:
        return OPT_TAG[tag], "given:@" + tag
    if tpl in OPT_TPL:
        return OPT_TPL[tpl], "given:" + tpl
    if OPT["key"] and VK.cfg_tpl(parse_key(OPT["key"])) == tpl:
        return OPT["key"], "given"
    return default_key(d, sizes, cc), "default"


def set_keys(arg):
    """--vqb_key value: 'KEY' -> OPT["key"]; '<tpl>=KEY[,<tpl>=KEY ..]' -> OPT_TPL (keys checked against the template);
    '@<tag>=KEY' items -> OPT_TAG (checked against the codebook's template when the backend is built)"""
    if "=" not in arg:
        OPT["key"] = arg
        return
    for item in arg.split(","):
        t, _, k = item.partition("=")
        if t.startswith("@"):
            rg_cfg(k)
            OPT_TAG[t[1:]] = k
            continue
        rg_cfg(k, t)
        OPT_TPL[t] = k


# ------------------------------------------------------------------------------------------------------------ build
_EXT = {}


def build(cfgs):
    """torch extension with the RG instances of cfgs for this device's arch; under torch.distributed rank 0 builds first."""
    cc = torch.cuda.get_device_capability()
    arch = f"{cc[0]}.{cc[1]}"
    keys = sorted(rg_key(c) for c in cfgs)
    name = "vqb_l4_" + hashlib.md5(("|".join(keys) + arch).encode()).hexdigest()[:10] + f"_sm{cc[0]}{cc[1]}"
    if name in _EXT:
        return _EXT[name]
    ch = _cuda_home()
    d = Path(CFG["paths"]["vqb_build"]) / name

    def _build():
        d.mkdir(parents=True, exist_ok=True)
        body = ['#include "vqgen_l4.cuh"', "namespace {"]
        for j, c in enumerate(cfgs):
            body.append(f"struct C{j} {{ " + " ".join(f"static constexpr int {f} = {c.get(f, 0)};"
                                                     for f in VK.FIELDS + VK.NEWF + ("RG",)) + " };")
            body.append(f'static vg4::Reg r{j}("{rg_key(c)}", &vg4::launch<C{j}>, &vg4::attr<C{j}>);')
        body.append("}")
        txt = "\n".join(body) + "\n"
        f = d / f"tu_{hashlib.md5(txt.encode()).hexdigest()[:12]}.cu"
        if not f.exists():
            f.write_text(txt)
        return _ce_load(name, [str(CSRC / "vqgen_l4_main.cpp"), str(f)], [str(CSRC)], d, arch, ch,
                        ["-O3", "-lineinfo", "--use_fast_math", "-ccbin", "/usr/bin/g++-11"])
    mod = _rank0_first(_build)
    _EXT[name] = (mod, {"name": name, "arch": arch, "cuda_home": ch, "dir": str(d), "keys": keys})
    return _EXT[name]


def _cuda_home():
    search = [CFG["host"]["cuda_home"]] * bool(CFG["host"]["cuda_home"]) + list(CFG["kernel"]["cuda_home_search"])
    return os.environ.get("VQB_CUDA_HOME") or next((p for p in search if Path(p, "bin", "nvcc").exists()), None)


def _ce_load(name, srcs, incs, d, arch, ch, cflags):
    """torch.utils.cpp_extension.load with the local toolchain (CUDA_HOME = ch, gcc-11, MAX_JOBS = L4_JOBS or 6, arch
    only), environment restored after"""
    import torch.utils.cpp_extension as CE
    old = {k: os.environ.get(k) for k in ("CUDA_HOME", "TORCH_CUDA_ARCH_LIST", "MAX_JOBS", "CC", "CXX")}
    old_ch = CE.CUDA_HOME
    os.environ.update(TORCH_CUDA_ARCH_LIST=arch, MAX_JOBS=os.environ.get("L4_JOBS", str(CFG["host"]["compile_jobs"])), CC="/usr/bin/gcc-11",
                      CXX="/usr/bin/g++-11")
    if ch:
        os.environ["CUDA_HOME"] = ch
        CE.CUDA_HOME = ch  # read at import time by cpp_extension; set for this build, restored after
    try:
        return CE.load(name, srcs, extra_include_paths=incs, extra_cuda_cflags=cflags, build_directory=str(d),
                       verbose=False)
    finally:
        CE.CUDA_HOME = old_ch
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def _rank0_first(fn):
    import torch.distributed as dist
    if dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1:
        if dist.get_rank() == 0:
            mod = fn()
            dist.barrier()
        else:
            dist.barrier()
            mod = fn()
        return mod
    return fn()


ENC_EXT = {}


def build_enc():
    """the CUDA encoder extension (csrc/vqb_enc.cu) for this device's arch; no --use_fast_math (IEEE div / fma as
    written)"""
    cc = torch.cuda.get_device_capability()
    if cc in ENC_EXT:  # per-call fast path (no source read: the per-round encode calls this every round)
        return ENC_EXT[cc]
    arch = f"{cc[0]}.{cc[1]}"
    src = CSRC / "vqb_enc.cu"
    name = "vqb_enc_" + hashlib.md5((src.read_text() + arch).encode()).hexdigest()[:10] + f"_sm{cc[0]}{cc[1]}"
    if name not in ENC_EXT:
        d = Path(CFG["paths"]["vqb_build"]) / name
        ch = _cuda_home()

        def _b():
            d.mkdir(parents=True, exist_ok=True)
            return _ce_load(name, [str(src)], [], d, arch, ch, ["-O3", "-lineinfo", "-ccbin", "/usr/bin/g++-11"])
        ENC_EXT[name] = (_rank0_first(_b), {"name": name, "arch": arch, "cuda_home": ch, "dir": str(d)})
    ENC_EXT[cc] = ENC_EXT[name]
    return ENC_EXT[name]


ENCG_EXT = {}


def build_encg():
    """the generic CUDA encoder extension (csrc/vqb_encg.cu) for this device's arch; flags as build_enc"""
    cc = torch.cuda.get_device_capability()
    if cc in ENCG_EXT:
        return ENCG_EXT[cc]
    arch = f"{cc[0]}.{cc[1]}"
    src = CSRC / "vqb_encg.cu"
    name = "vqb_encg_" + hashlib.md5((src.read_text() + arch).encode()).hexdigest()[:10] + f"_sm{cc[0]}{cc[1]}"
    if name not in ENCG_EXT:
        d = Path(CFG["paths"]["vqb_build"]) / name
        ch = _cuda_home()

        def _b():
            d.mkdir(parents=True, exist_ok=True)
            return _ce_load(name, [str(src)], [], d, arch, ch, ["-O3", "-lineinfo", "-ccbin", "/usr/bin/g++-11"])
        ENCG_EXT[name] = (_rank0_first(_b), {"name": name, "arch": arch, "cuda_home": ch, "dir": str(d)})
    ENCG_EXT[cc] = ENCG_EXT[name]
    return ENCG_EXT[name]


def kernel_attr(mod, c):
    regs, sm, e, loc = mod.attr(rg_key(c))
    return {"regs": regs, "smem": sm, "local_bytes": loc, "attr_err": e, "smem_l4": VK.smem(c)}


# ----------------------------------------------------------------------------------------------------- encoders
@triton.jit
def _vqb_mean(KVC, MB, SD, BLO, BHI, s_lkv, s_bh, NBLKC, BH, HKV: tl.constexpr, SK: tl.constexpr, D: tl.constexpr,
              NB: tl.constexpr):
    """block mean of block BLO[b] + j (if < BHI[b]) of (layer-side lkv, bh): MB <- (mean / sd) fp16; rows < SK left out"""
    lkv = tl.program_id(0).to(tl.int64)
    bh = tl.program_id(1)
    j = tl.program_id(2)
    b = bh // HKV
    h = bh % HKV
    blk = tl.load(BLO + b) + j
    if blk < tl.load(BHI + b):
        t = blk * NB + tl.arange(0, NB)
        dd = tl.arange(0, D)
        x = tl.load(KVC + lkv * s_lkv + bh * s_bh + t[:, None] * D + dd[None, :]).to(tl.float32)
        ok = t >= SK
        x = tl.where(ok[:, None], x, 0.0)
        mean = tl.sum(x, 0) / tl.sum(ok.to(tl.float32), 0)
        sd = tl.load(SD + (lkv * HKV + h) * D + dd)
        tl.store(MB + ((lkv * BH + bh) * NBLKC + blk) * D + dd, (mean / sd).to(tl.float16))


@triton.jit
def _vqb_enc(KVC, PL, MB, CB, SD, BLO, BHI, s_lkv, s_bh, p_lkv, p_bh, NBLKC, BH, HKV: tl.constexpr, D: tl.constexpr,
             DS: tl.constexpr, NSV: tl.constexpr, C: tl.constexpr, NB: tl.constexpr):
    """codes of block BLO[b] + j: per sub-vector v the argmin over the C codewords of |c|^2 - 2 x.c, x = (k - m_b) / sd
    with the stored fp16 m_b / sd (fp32 math, first index on ties as torch argmin)"""
    lkv = tl.program_id(0).to(tl.int64)
    bh = tl.program_id(1)
    j = tl.program_id(2)
    b = bh // HKV
    h = bh % HKV
    blk = tl.load(BLO + b) + j
    if blk < tl.load(BHI + b):
        t = blk * NB + tl.arange(0, NB)
        ci = tl.arange(0, C)
        xb = KVC + lkv * s_lkv + bh * s_bh + t * D
        mbp = MB + ((lkv * BH + bh) * NBLKC + blk) * D
        sdp = SD + (lkv * HKV + h) * D
        cbp = CB + (lkv * HKV + h) * C * DS
        dst = PL + lkv * p_lkv + bh * p_bh + t * NSV
        for v in range(NSV):
            dot = tl.zeros([NB, C], dtype=tl.float32)
            cn = tl.zeros([C], dtype=tl.float32)
            for k in tl.static_range(DS):
                chn = v * DS + k
                sdc = tl.load(sdp + chn)
                mbc = tl.load(mbp + chn).to(tl.float32)
                xs = (tl.load(xb + chn).to(tl.float32) - mbc * sdc) / sdc
                ck = tl.load(cbp + ci * DS + k)
                dot += xs[:, None] * ck[None, :]
                cn += ck * ck
            code = tl.argmin(cn[None, :] - 2.0 * dot, 1)
            tl.store(dst + v, code.to(tl.uint8))


def encode_blocks_v1(tc, codes, mb, cb32, sd, blo, bhi, nj):
    """the first vqb encoder (9fff176): block-mean kernel + encode kernel. Kept for comparison (VQB_ENC=v1). Its encode
    kernel holds a [128 tokens, 256 codewords] fp32 distance tile per sub-vector (128 fp32 / thread at 8 warps), which
    spills; see vqb_enc_bench.py."""
    Lr, _, B, Hkv, T, Dd = tc.shape
    BH = B * Hkv
    nblkc = mb.shape[3]
    grid = (Lr * 2, BH, nj)
    _vqb_mean[grid](tc, mb, sd, blo, bhi, B * Hkv * T * Dd, T * Dd, nblkc, BH, HKV=Hkv, SK=SINKS, D=Dd, NB=BLK,
                    num_warps=4)
    _vqb_enc[grid](tc, codes, mb, cb32, sd, blo, bhi, B * Hkv * T * Dd, T * Dd, codes.stride(1), codes.stride(2),
                   nblkc, BH, HKV=Hkv, D=Dd, DS=4, NSV=32, C=256, NB=BLK, num_warps=8)


@triton.jit
def _vqb_enc2(KVC, PL, MB, CB, CN, SD, BLO, BHI, s_lkv, s_bh, p_lkv, p_bh, NBLKC, BH, HKV: tl.constexpr,
              SK: tl.constexpr, NB: tl.constexpr, NSV: tl.constexpr, C: tl.constexpr, U: tl.constexpr,
              NT: tl.constexpr):
    """fused block mean + encode of block BLO[b] + j (if < BHI[b]) of (layer-side lkv, bh), d = 4, 1 stage.
    Tile: NB tokens x NSV sub-vectors, channel 4 v + k held as 4 fp32 [NB, NSV] tensors (x0..x3).
      mean  per channel over the block's rows >= SK (fixed tl.sum tree, one program per block: deterministic);
            stored as fp16 (mean / sd); x is standardised with the STORED value: xs = (x - m16 * sd) / sd
      argmin over the C codewords in ascending order, strict '<' -> the lowest index on exact ties (= torch argmin);
            dist = |c|^2 - 2 (((x0 c0 + x1 c1) + x2 c2) + x3 c3) in fp32 (explicit fma chain; |c|^2 = CN, computed by
            torch as (cb * cb).sum(-1) like kvtau_common.encode_stages). Running min in registers: no [NB, C] tile."""
    lkv = tl.program_id(0).to(tl.int64)
    bh = tl.program_id(1)
    j = tl.program_id(2) // (NB // NT)
    part = tl.program_id(2) % (NB // NT)
    b = bh // HKV
    h = bh % HKV
    blk = tl.load(BLO + b) + j
    if blk < tl.load(BHI + b):
        t = blk * NB + tl.arange(0, NB)
        v = tl.arange(0, NSV)
        xb = KVC + lkv * s_lkv + bh * s_bh + t[:, None] * (4 * NSV) + v[None, :] * 4
        okf = (t >= SK).to(tl.float32)
        cnt = tl.sum(okf, 0)
        okm = (t >= SK)[:, None]
        sdp = SD + (lkv * HKV + h) * (4 * NSV) + v * 4
        mbp = MB + ((lkv * BH + bh) * NBLKC + blk) * (4 * NSV) + v * 4
        x0 = tl.load(xb + 0).to(tl.float32)
        x1 = tl.load(xb + 1).to(tl.float32)
        x2 = tl.load(xb + 2).to(tl.float32)
        x3 = tl.load(xb + 3).to(tl.float32)
        s0 = tl.load(sdp + 0)
        s1 = tl.load(sdp + 1)
        s2 = tl.load(sdp + 2)
        s3 = tl.load(sdp + 3)
        m0 = (tl.sum(tl.where(okm, x0, 0.0), 0) / cnt / s0).to(tl.float16)
        m1 = (tl.sum(tl.where(okm, x1, 0.0), 0) / cnt / s1).to(tl.float16)
        m2 = (tl.sum(tl.where(okm, x2, 0.0), 0) / cnt / s2).to(tl.float16)
        m3 = (tl.sum(tl.where(okm, x3, 0.0), 0) / cnt / s3).to(tl.float16)
        if part == 0:  # every part of the block computes the same mean (same code, same tree); one stores it
            tl.store(mbp + 0, m0)
            tl.store(mbp + 1, m1)
            tl.store(mbp + 2, m2)
            tl.store(mbp + 3, m3)
        if NT < NB:  # this program encodes tokens [part NT, (part + 1) NT) of the block
            t = blk * NB + part * NT + tl.arange(0, NT)
            xb = KVC + lkv * s_lkv + bh * s_bh + t[:, None] * (4 * NSV) + v[None, :] * 4
            x0 = tl.load(xb + 0).to(tl.float32)
            x1 = tl.load(xb + 1).to(tl.float32)
            x2 = tl.load(xb + 2).to(tl.float32)
            x3 = tl.load(xb + 3).to(tl.float32)
        x0 = (x0 - (m0.to(tl.float32) * s0)[None, :]) / s0[None, :]
        x1 = (x1 - (m1.to(tl.float32) * s1)[None, :]) / s1[None, :]
        x2 = (x2 - (m2.to(tl.float32) * s2)[None, :]) / s2[None, :]
        x3 = (x3 - (m3.to(tl.float32) * s3)[None, :]) / s3[None, :]
        cbp = CB + (lkv * HKV + h) * (C * 4)
        cnp = CN + (lkv * HKV + h) * C
        best = tl.full([NT, NSV], float("inf"), tl.float32)
        idx = tl.zeros([NT, NSV], dtype=tl.int32)
        for c0 in range(0, C, U):
            for u in tl.static_range(U):
                c = c0 + u
                q = cbp + c * 4
                dot = x0 * tl.load(q)
                dot = tl.fma(x1, tl.load(q + 1), dot)
                dot = tl.fma(x2, tl.load(q + 2), dot)
                dot = tl.fma(x3, tl.load(q + 3), dot)
                dd = tl.load(cnp + c) - 2.0 * dot
                lt = dd < best
                best = tl.where(lt, dd, best)
                idx = tl.where(lt, c, idx)
        tl.store(PL + lkv * p_lkv + bh * p_bh + t[:, None] * NSV + v[None, :], idx.to(tl.uint8))


# encoder implementation: cuda (default; csrc/vqb_enc.cu), v2 (the same definition in Triton, 1.2x slower on the 4090),
# v1 (the first encoder of 9fff176). warps 16 / U 4 / NT 128 = the best Triton v2 setting on the 4090 (vqb_enc_bench).
ENC = {"impl": os.environ.get("VQB_ENC", CFG["kernel"]["encoder"]), "U": 4, "warps": 16, "NT": 128}


def encode_blocks(tc, codes, mb, cb32, sd, blo, bhi, nj, cn=None):
    """tc [L, 2, B, Hkv, T, D] bf16 (all layers); codes [L, 2, B*Hkv, Tc, 32] uint8; mb [L, 2, B*Hkv, Tc/128, 128] fp16;
    cb32 [L, 2, Hkv, 256, 4] fp32; sd [L, 2, Hkv, 128] fp32; blo / bhi int32 [B] (block index range per sequence);
    nj = max blocks per sequence of this launch (grid z); cn = |c|^2 [L, 2, Hkv, 256] fp32 (computed if None).
    One fused launch for all layers / sides / heads / blocks: VQB_ENC=cuda (default, csrc/vqb_enc.cu) or v2 (Triton
    _vqb_enc2), bit-identical codes up to fp32 near-ties; v1 = the old kernel pair."""
    if ENC["impl"] == "v1":
        return encode_blocks_v1(tc, codes, mb, cb32, sd, blo, bhi, nj)
    Lr, _, B, Hkv, T, Dd = tc.shape
    assert Dd == 128 and tc.stride(-1) == 1 and tc.stride(-2) == Dd and codes.stride(-1) == 1 and mb.is_contiguous()
    if cn is None:
        cn = (cb32 * cb32).sum(-1).contiguous()
    BH = B * Hkv
    if ENC["impl"] == "cuda":
        assert tc.stride(2) == Hkv * tc.stride(3) and tc.stride(0) == 2 * tc.stride(1)
        mod = build_enc()[0]
        mod.encode(tc.view(Lr * 2, BH, T, Dd), codes.view(Lr * 2, BH, codes.shape[3], 32),
                   mb.view(Lr * 2, BH, mb.shape[3], Dd), cb32.view(Lr * 2, Hkv, 256, 4), cn.view(Lr * 2, Hkv, 256),
                   sd.view(Lr * 2, Hkv, Dd), blo, bhi, nj, Hkv, SINKS)
        return
    grid = (Lr * 2, BH, nj * (BLK // ENC["NT"]))
    _vqb_enc2[grid](tc, codes, mb, cb32, cn, sd, blo, bhi, tc.stride(1), tc.stride(3), codes.stride(1),
                    codes.stride(2), mb.shape[3], BH, HKV=Hkv, SK=SINKS, NB=BLK, NSV=32, C=256, U=ENC["U"],
                    NT=ENC["NT"], num_warps=ENC["warps"])


def encode_blocks_g(tc, codes, mb, cbs, cns, sd, blo, bhi, nj):
    """generic encoder (csrc/vqb_encg.cu), one fused launch: tc [L, 2, B, Hkv, T, D] bf16; codes [L, 2, S, B*Hkv, Tc,
    128 / d] uint8 (contiguous); mb [L, 2, B*Hkv, Tc/128, 128] fp16; cbs / cns: per stage [L, 2, Hkv, K_s, d] fp32 and
    |c|^2 [L, 2, Hkv, K_s] fp32; sd [L, 2, Hkv, 128] fp32; blo / bhi / nj as encode_blocks"""
    Lr, _, B, Hkv, T, Dd = tc.shape
    S, d = codes.shape[2], cbs[0].shape[-1]
    BH = B * Hkv
    assert Dd == 128 and tc.stride(-1) == 1 and tc.stride(-2) == Dd and codes.is_contiguous() and mb.is_contiguous()
    assert tc.stride(2) == Hkv * tc.stride(3) and tc.stride(0) == 2 * tc.stride(1) and len(cbs) == S
    cv = codes.view(Lr * 2, S, BH, codes.shape[4], Dd // d).transpose(0, 1)  # [S, L*2, BH, Tc, 128 / d] view
    e = torch.empty(0, device=tc.device)
    build_encg()[0].encode(tc.view(Lr * 2, BH, T, Dd), cv, mb.view(Lr * 2, BH, mb.shape[3], Dd),
                           cbs[0].view(Lr * 2, Hkv, -1, d), cns[0].view(Lr * 2, Hkv, -1),
                           cbs[1].view(Lr * 2, Hkv, -1, d) if S == 2 else e, cns[1].view(Lr * 2, Hkv, -1) if S == 2 else e,
                           sd.view(Lr * 2, Hkv, Dd), blo, bhi, nj, Hkv, SINKS)


# ------------------------------------------------------------------------------------------------------- format
def cb_path(tag):
    root = CFG["paths"]["cb_dir"]
    p = os.path.join(root, f"cb_d8K256x2_post_cn_{tag}.pt")
    return p if os.path.exists(p) else os.path.join(root, f"cb_{tag}.pt")


class Fmt:
    """codebook / scales of one tag at stage prefix `level`, this rank's kv-heads (rank = m.rank, 0 if absent). The
    template (d, sizes) comes from the file: d 4 / 8, the first `level` (1 or 2) of its sizes, each <= 256, K2 <= K1."""

    def __init__(self, tag, m, level=1):
        self.path = cb_path(tag)
        st = torch.load(self.path, map_location="cpu", weights_only=False)
        d, sizes = st["d"], list(st["sizes"])
        assert 1 <= level <= min(len(sizes), 2), (self.path, sizes, level)
        sizes = sizes[:level]
        assert d in (4, 8) and all(k <= 256 and k & (k - 1) == 0 for k in sizes) and sizes == sorted(sizes, reverse=True), \
            (self.path, d, sizes)
        assert st["layout"] == "hf" and st.get("post_rope"), self.path
        assert not st.get("per_pos", False) and st.get("mu") is not None, self.path
        assert st.get("d_layer") is None or all(x == d for x in st["d_layer"]), (self.path, "per-layer d mixes")
        self.d, self.sizes, self.S, self.nsv = d, sizes, level, D // d
        self.tpl = VK.tpl_name(d, sizes)
        self.legacy = (d, sizes) == (4, [256])  # the d4 K256 1-stage template of csrc/vqb_enc.cu (P12 path)
        rank = getattr(m, "rank", 0)
        h0, h1 = rank * m.hkv, (rank + 1) * m.hkv
        cbs = [torch.stack([torch.stack([st["cb"][l][kv][s][h0:h1].float() for kv in range(2)]) for l in range(NL)])
               for s in range(level)]  # per stage [L, 2, Hkv, K_s, d]
        self.cbs32 = [cb.cuda().contiguous() for cb in cbs]
        self.cns = [(c * c).sum(-1).contiguous() for c in self.cbs32]  # |c|^2 fp32 [L, 2, Hkv, K_s]
        self.cb32, self.cn = self.cbs32[0], self.cns[0]  # stage 1 (the d4K256 encoders)
        self.tent = sum(sizes)  # table entries per (layer, side, kv-head): stage 2 right after stage 1
        # fp16 tables (file values are fp16) [L, 2, Hkv, tent * d]
        self.tab = torch.cat(cbs, 3).half().reshape(NL, 2, m.hkv, self.tent * d).cuda().contiguous()
        mu = torch.stack([torch.stack([st["mu"][l][kv][h0:h1].float() for kv in range(2)]) for l in range(NL)])
        sd = torch.stack([torch.stack([st["sd"][l][kv][h0:h1].float() for kv in range(2)]) for l in range(NL)])
        self.sd = sd.cuda().contiguous()
        self.mud = (mu / sd).cuda().contiguous()
        self.tabu8 = self.tab.view(torch.uint8)  # [L, 2, Hkv, tent * d * 2] bytes
        self.cb_exact_fp16 = all(torch.equal(st["cb"][l][kv][s].half().float(), st["cb"][l][kv][s].float())
                                 for l in range(NL) for kv in range(2) for s in range(level))
        self.bits = VF.stage_bits(sizes, d)  # nominal bits / element (codes are stored one byte each: 8 S / d)

    def describe(self):
        return (f"{self.tpl} (d{self.d}, K {'+'.join(map(str, self.sizes))}, {self.S} stage{'s' * (self.S > 1)}, "
                f"{self.bits:g} bit/elem nominal, {8 * self.S / self.d:g} stored)")


# -------------------------------------------------------------------------------------------------------- draft
# per-SM limits for the resident-block count of the wave splits: smem per SM (bytes, incl. 1 KB reserved per block),
# threads, blocks; 64 K registers in 256-register warp units (CUDA occupancy rules; A100 / H100-H200 / Ada)
SM_LIM = {(8, 0): (164 * 1024, 2048, 32), (8, 6): (100 * 1024, 1536, 16), (8, 9): (100 * 1024, 1536, 24),
          (9, 0): (228 * 1024, 2048, 32)}


def blocks_per_sm(nw, regs, smem, cc):
    """resident blocks per SM of a kernel with nw warps, regs registers per thread and smem dynamic bytes per block"""
    sm_b, thr, nblk = SM_LIM.get(tuple(cc), SM_LIM[(8, 0)])
    wr = -(-regs * 32 // 256) * 256
    by_r = 65536 // (wr * nw) if regs else nblk
    return max(1, min(by_r, sm_b // (smem + 1024), thr // (nw * 32), nblk))


def vq_wave_splits(B, hkv, nvq, unit, bps, sms, smax_cap=64):
    """--vqb_splits wave: splits s with B Hkv s about w x SMs x b blocks (w = 1, 2, 3, 4; b = 1 .. bps resident blocks per
    SM; floor and ceil), plus 1, 2, 3; at most smax_cap and at least one tile group (unit tokens) per chunk. b < bps
    matters at small B Hkv (32k B1: best 26-27 splits = 2 x 108 blocks at 3 blocks / SM; E13 vq_splits kernel sweep)."""
    ss = {1, 2, 3}
    for b in range(1, max(1, bps) + 1):
        for w in (1, 2, 3, 4):
            tgt = w * sms * b
            ss |= {max(1, tgt // (B * hkv)), max(1, -(-tgt // (B * hkv)))}
    smax = min(smax_cap, max(1, -(-nvq // unit)))
    return sorted(s for s in ss if s <= smax)


def vq_candidates(nvq, unit, splits):
    out = set()
    for s in splits:
        ch = -(-(-(-nvq // s)) // unit) * unit
        out.add((-(-nvq // ch), ch))
    return sorted(out)


class VQBStep(Step):
    """draft step (M = 1): sinks + window bf16 (index list + range), VQ over [16, vhi) into slots [bs, bs + vs)"""

    def __init__(self, be, M, m0, plan):
        assert M == 1, "vqb: draft steps only (M = 1)"
        m, st = be.m, be.st
        self.m, self.st, self.M, self.m0, self.d = m, st, M, m0, be
        B, hkv = st.B, m.hkv
        dev = "cuda"
        self.qpos = torch.zeros(B, dtype=torch.int32, device=dev)
        self.blo = torch.zeros(B, dtype=torch.int32, device=dev)
        self.bhi = torch.zeros(B, dtype=torch.int32, device=dev)
        self.vhi = torch.zeros(B, dtype=torch.int32, device=dev)
        self.out = torch.empty(B * M, m.hq * D, dtype=torch.bfloat16, device=dev)
        self.plan = plan
        (bs, _), (vs, vch) = plan
        assert vch % be.unit == 0, (vch, be.unit)
        self.spt = bs + vs
        self.ws = EK.workspace(B, hkv, m.G, M, self.spt)

    def _prep(self):
        torch.add(self.qpos, 1, out=self.bhi)
        torch.minimum(self.qpos + (1 - self.d.R), self.d.cend, out=self.vhi)
        self.blo.copy_(self.vhi)

    def attend(self, qkv, l):
        m, st, d, M = self.m, self.st, self.d, self.M
        tcl = st.tc[l]
        EK.append_kv(qkv, tcl, m.inv, self.qpos, M, m.hq)
        (bs, bch), _ = self.plan
        EK.bf_partial(qkv, tcl[0], tcl[1], m.inv, self.ws, self.spt, 0, bs, bch, self.blo, self.bhi, self.qpos, M, m.G,
                      d.sinks, d.nsinks)
        d.vq(self, qkv, l)
        return EK.combine(self.ws, self.spt, self.out, st.B, m.hkv, m.G, M)


class VQB(AttentionBackend):
    kind = "vqb"

    def __init__(self, name, m, st, cb=None):
        super().__init__(name, m, st)
        self.cb = cb
        self.stream = False
        tag, level, self.R = parse_name(name)
        assert self.R >= 1
        self.fmt = Fmt(tag, m, level)
        self.tag, self.level = tag, level
        cc = tuple(torch.cuda.get_device_capability())
        if OPT["key"] is None:  # the e2e_vqb driver sets it before the model loads; else the device default
            OPT["key"] = KEYS.get(cc)
        key, self.key_src = key_for(self.fmt.tpl, self.fmt.d, self.fmt.sizes, cc, tag)
        self.cfg = rg_cfg(key, self.fmt.tpl)
        self.ext, self.ext_info = build([self.cfg])
        self.kkey = rg_key(self.cfg)
        self.unit = 16 * self.cfg["SUB"] * self.cfg["NW"]

    @classmethod
    def matches(cls, name):
        return parse_name(name) is not None and not name.startswith("vqpL")

    def encode(self, blo, bhi, nj):
        """encode blocks [blo[b], bhi[b]) of every sequence (module doc 'encode'): d4K256 with VQB_ENC cuda / v2 / v1 ->
        encode_blocks (the unchanged P12 path), every other template (or VQB_ENC=cudag) -> encode_blocks_g"""
        f, st = self.fmt, self.st
        if f.legacy and ENC["impl"] != "cudag":
            encode_blocks(st.tc, self.codes[:, :, 0], self.mb, f.cb32, f.sd, blo, bhi, nj, f.cn)
            return
        assert ENC["impl"] in ("cuda", "cudag"), (f"VQB_ENC={ENC['impl']}: the Triton encoders cover d4K256 only; "
                                                  f"template {f.tpl} needs cuda / cudag")
        encode_blocks_g(st.tc, self.codes, self.mb, f.cbs32, f.cns, f.sd, blo, bhi, nj)

    @torch.no_grad()
    def build(self, tc, qlast):
        m, st, B, hkv = self.m, self.st, self.st.B, self.m.hkv
        dev = "cuda"
        if not hasattr(self, "codes"):
            self.Tc = -(-st.T // BLK) * BLK
            self.codes = torch.zeros(NL, 2, self.fmt.S, B * hkv, self.Tc, self.fmt.nsv, dtype=torch.uint8, device=dev)
            self.mb = torch.zeros(NL, 2, B * hkv, self.Tc // BLK, D, dtype=torch.float16, device=dev)
            self.sinks = torch.arange(SINKS, device=dev, dtype=torch.int32)[None, None].expand(B, hkv, SINKS).contiguous()
            self.nsinks = torch.full((B * hkv,), SINKS, device=dev, dtype=torch.int32)
            self.lo = torch.full((B,), SINKS, device=dev, dtype=torch.int32)
            self.cend0 = torch.tensor([P // BLK * BLK for P in st.P_list], device=dev, dtype=torch.int32)
            self.cend = self.cend0.clone()
            self.blo0 = torch.zeros(B, device=dev, dtype=torch.int32)
            self.blo = torch.zeros(B, device=dev, dtype=torch.int32)
            self.bhi = torch.zeros(B, device=dev, dtype=torch.int32)
        self.cend.copy_(self.cend0)
        self.encode(self.blo0, self.cend0 // BLK, max(st.P_list) // BLK)

    def on_reset(self):  # each st.reset(): coded region back to the prompt's blocks
        self.cend.copy_(self.cend0)

    def on_round(self, st, gamma):
        """the per-round encode graph body (after acceptance: st.length = verified length)"""
        nj = gamma // BLK + 2

        def enc_fn():
            torch.div(self.cend, BLK, rounding_mode="floor", out=self.blo)
            torch.div(st.length, BLK, rounding_mode="floor", out=self.bhi)
            self.encode(self.blo, self.bhi, nj)
            torch.mul(self.bhi, BLK, out=self.cend)
        return enc_fn

    def free(self):
        for k in ("idx", "nidx", "codes", "ncomp", "src", "sinks", "nsinks", "vlo", "zero",
                  "mb", "lo", "cend0", "cend", "blo0", "blo", "bhi"):
            if hasattr(self, k):
                delattr(self, k)

    def step(self, M, m0=0, plan=None):
        return VQBStep(self, M, m0, plan)

    def nv_max(self, st):
        return SINKS + self.R + 32, st.Pmax + st.gen + 32

    def vq(self, a, qkv, l):
        """VQ partial of layer l for step a: slots [bs, bs + vs) of a.ws"""
        (bs, _), (vs, vch) = a.plan
        OP, MP, LP, _ = a.ws
        f = self.fmt
        self.ext.run_rg(self.kkey, qkv, self.codes[l, 0], self.codes[l, 1], f.tabu8[l, 0], f.tabu8[l, 1], self.m.inv,
                        OP, MP, LP, [f.sd[l, 0], f.mud[l, 0], f.sd[l, 1], f.mud[l, 1]], [self.mb[l, 0], self.mb[l, 1]],
                        a.qpos, self.lo, a.vhi, vch, EK.D_SCALE, vs, a.spt, bs, self.Tc, self.m.hkv,
                        self.st.B * self.m.hkv)

    def tune(self, M, timeit):
        """bf16 candidates as the generic tuner, VQ candidates (splits, chunk) from OPT["splits"] with chunk a multiple of
        16 SUB NW; CUDA-graph time of the attention of all layers at the start of decode, median of reps."""
        st = self.st
        B, hkv = st.B, self.m.hkv
        nb, nvq = self.nv_max(st)
        res = {}
        bf_c = T.bf_candidates(B, hkv, nb)
        vq_c = vq_candidates(nvq, self.unit, OPT["splits"])
        v0 = vq_c[len(vq_c) // 2]  # the VQ plan of the bf16 phase (same in both modes)
        wave = None
        if OPT.get("splits_mode", "pow2") == "wave":  # kernel.splits_mode: the pow2 candidates plus the wave-based ones
            ka = kernel_attr(self.ext, self.cfg)
            cc = tuple(torch.cuda.get_device_capability())
            sms = torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count
            bps = blocks_per_sm(self.cfg["NW"], ka["regs"], ka["smem"], cc)
            ws = vq_wave_splits(B, hkv, nvq, self.unit, bps, sms)
            v_pow2 = vq_c
            vq_c = sorted(set(vq_c) | set(vq_candidates(nvq, self.unit, ws)))
            wave = {"sms": sms, "blocks_per_sm": bps, "regs": ka["regs"], "smem": ka["smem"], "B_x_Hkv": B * hkv,
                    "nvq": nvq, "wave_splits": ws, "pow2_cands": v_pow2, "cands": vq_c}
        best = T.search(bf_c, vq_c, v0, timeit, res, True)
        f = self.fmt
        gen_enc = not (f.legacy and ENC["impl"] != "cudag")
        enc_ext = (build_encg()[1] if gen_enc else build_enc()[1]) if ENC["impl"] in ("cuda", "cudag") else None
        info = {"attn_ms": best[0], "candidates": res, "vqb": {
            "key": self.kkey, "key_source": self.key_src, "template": f.tpl, "level": self.level,
            "kernel": kernel_attr(self.ext, self.cfg), "build": self.ext_info, "cb": f.path,
            "cb_fp16_exact": f.cb_exact_fp16, "R": self.R, "unit": self.unit, "splits_tried": OPT["splits"],
            "selftest": SELFTEST.get(f"{self.tag}:L{self.level}", SELFTEST),
            "encoder": dict(ENC, ext=enc_ext, generic=gen_enc),
            "cfg": {"hash": CFG_HASH, "resolved": CFG},
            "format": f"{f.describe()}, post-RoPE K/V, 128-token block mean (block 0 w/o 16 sinks), "
            "sinks [0,16) + window [min(qpos+1-R, cend), qpos] bf16, coded region [16, min(qpos+1-R, cend))"}}
        if wave is not None:  # wave mode only (pow2 records as before)
            wave["chosen"] = best[1][1]
            info["vqb"]["splits_mode"] = "wave"
            info["vqb"]["vq_wave"] = wave
        return best[1], info

    def memory_bytes(self):
        f = self.fmt
        return {"codes": tbytes(self.codes), "block_means": tbytes(self.mb), "tables_fp16": tbytes(f.tab),
                "scales_fp32": tbytes(f.sd, f.mud), "encode_cb_fp32": tbytes(*f.cbs32),
                "sink_idx": tbytes(self.sinks, self.nsinks, self.lo),
                "state": tbytes(self.cend0, self.cend, self.blo0, self.blo, self.bhi)}

    @classmethod
    def reference_kv(cls, name):
        """the same tau name (vq<fmt>L<k>+r<R>, fmt p<tag>b128kv, the same stage prefix k), with its block-mean format
        registered (= E44_BMU '<tag>:128:KV'); tau / e2e difference: module doc 'vs tau'"""
        from specrq.tau import views as TV
        tag = parse_name(name)[0]
        if f"p{tag}b128kv" not in TV.BLOCK:
            TV.register_block(tag, 128, "KV")
        return name

    def describe(self):
        r = {"name": self.name, "kind": self.kind, "window": "0 (sinks / window read from the target bf16 cache)",
             "template": self.fmt.tpl, "format": self.fmt.describe(), "bits_per_elem_nominal": self.fmt.bits}
        if hasattr(self, "codes"):  # stored bits: one byte per code per stage
            r["bits_per_elem_codes"] = 8 * tbytes(self.codes) / (self.codes.shape[0] * 2 * self.codes.shape[3]
                                                                 * self.Tc * 128)
        return r


# ------------------------------------------------------------------------------------------------------ selftest
def ref_attention(qkv, Kd, Vd, qpos, inv, hq, hkv):
    """fp32 attention of one query per sequence: qkv [B, ...] (pre-RoPE q), Kd / Vd lists per b of [Hkv, n_b, D]
    (keys / values of positions 0 .. qpos[b]) -> [B, hq * D]"""
    B = qkv.shape[0]
    G = hq // hkv
    out = []
    for b in range(B):
        q = qkv[b, :hq * D].float().view(hq, D)
        ang = float(qpos[b]) * inv
        cos, sin = torch.cat([ang.cos()] * 2), torch.cat([ang.sin()] * 2)
        qr = (q * cos + torch.cat([-q[:, D // 2:], q[:, :D // 2]], -1) * sin).to(torch.bfloat16).float()
        k = Kd[b].repeat_interleave(G, 0)
        v = Vd[b].repeat_interleave(G, 0)
        p = torch.softmax(torch.einsum("hd,htd->ht", qr, k) / math.sqrt(D), -1)
        out.append(torch.einsum("ht,htd->hd", p, v).reshape(-1))
    return torch.stack(out)


def decode_codes(d, l, b, n):
    """fp32 decoded K / V [Hkv, n, D] of positions [0, n) from the draft's codes / fp16 block means / fp16 tables"""
    hkv, f = d.m.hkv, d.fmt
    out = []
    for kv in range(2):
        tab = f.tab[l, kv].float().view(hkv, f.tent, f.d)
        x = 0
        for s_ in range(f.S):  # stage s_ entries start at sum of the previous stages' K
            c = d.codes[l, kv, s_, b * hkv:(b + 1) * hkv, :n].long() + sum(f.sizes[:s_])  # [Hkv, n, 128 / d]
            x = x + torch.gather(tab[:, None].expand(-1, n, -1, -1), 2,
                                 c[..., None].expand(-1, -1, -1, f.d)).reshape(hkv, n, D)
        mbv = d.mb[l, kv, b * hkv:(b + 1) * hkv].float().repeat_interleave(BLK, 1)[:, :n]
        out.append((x + mbv) * d.fmt.sd[l, kv][:, None])
    return out


def draft_reference(d, st, a, qkv, l, P_list):
    """fp32 reference of the vqb draft attention (layer l) at a's current qpos / vhi: sinks + window exact (target
    cache incl. the appended row), coded region decoded from the draft's own codes"""
    Kd, Vd = [], []
    for b in range(st.B):
        qp, vh = int(a.qpos[b]), int(a.vhi[b])
        Ke = st.tc[l, 0, b, :, :qp + 1].float()
        Ve = st.tc[l, 1, b, :, :qp + 1].float()
        if vh > SINKS:
            kc, vc = decode_codes(d, l, b, vh)
            Ke = Ke.clone(); Ve = Ve.clone()  # noqa: E702
            Ke[:, SINKS:vh], Ve[:, SINKS:vh] = kc[:, SINKS:vh], vc[:, SINKS:vh]
        Kd.append(Ke)
        Vd.append(Ve)
    return ref_attention(qkv, Kd, Vd, a.qpos.tolist(), d.m.inv, d.m.hq, d.m.hkv)


def selftest(tag="h4o4", hkv=8, Ps=(1021, 333), gen=64, R=128, seed=0, layer=3, level=1):
    """synthetic K / V (codebook mu / sd scale + per-block offsets), ragged B 2, two query positions per sequence
    (start of decode; and after one more block was completed and encoded by the round encoder): draft attention of
    the e2e path vs draft_reference. Pass: max |d| / max |ref| <= 2e-2 (bf16 output; ACC16 f16 P.V) and mean rel
    <= 5e-3. Uses kv-heads [0, hkv) of the codebook (rank 0). level = the stage prefix (draft vqp<tag>b128kvL<level>)."""
    from types import SimpleNamespace

    from specrq.kvq.kernels import split_plan
    g = torch.Generator(device="cuda").manual_seed(seed)
    hq = hkv * 4
    m = SimpleNamespace(hq=hq, hkv=hkv, G=4, inv=None)
    m.inv = (1.0 / (500000.0 ** (torch.arange(0, D, 2, device="cuda").float() / D))).contiguous()
    B = len(Ps)
    T_ = -(-(max(Ps) + gen + 64) // 64) * 64
    tc = torch.empty(NL, 2, B, hkv, T_, D, dtype=torch.bfloat16, device="cuda")
    st = SimpleNamespace(B=B, T=T_, gen=gen, tc=tc, P_list=list(Ps), Pmax=max(Ps))
    d = VQB(f"vqp{tag}b128kvL{level}+r{R}", m, st, None)
    mu = d.fmt.mud * d.fmt.sd
    nblk = T_ // BLK + 1
    for b in range(B):
        off = torch.randn(NL, 2, hkv, nblk, D, device="cuda", generator=g) * 0.5 * d.fmt.sd[:, :, :, None]
        x = mu[:, :, :, None] + d.fmt.sd[:, :, :, None] * torch.randn(NL, 2, hkv, T_, D, device="cuda", generator=g)
        x = x + off.repeat_interleave(BLK, 3)[:, :, :, :T_]
        tc[:, :, b] = x.to(torch.bfloat16)
    d.build(tc, None)
    res = []
    for step in range(2):
        if step == 1:  # advance sequence lengths past the next block boundary and run the round encoder
            length = torch.tensor([(P // BLK + 1) * BLK + 5 for P in Ps], device="cuda", dtype=torch.int32)
            st.length = length
            d.on_round(st, 6)()
        else:
            length = torch.tensor(list(Ps), device="cuda", dtype=torch.int32)
        for m0 in (0, 5):
            nvq = max(Ps) + gen
            vp = vq_candidates(nvq, d.unit, [4])[0]
            bp = split_plan(B, hkv, SINKS + R + 32, 64, 256)
            a = d.step(1, m0, (bp, vp))
            a.prep(length)
            qkv = (torch.randn(B, (hq + 2 * hkv) * D, device="cuda", generator=g) * 0.5).to(torch.bfloat16)
            o = a(qkv, layer).float()
            ref = draft_reference(d, st, a, qkv, layer, Ps)
            e = (o - ref).abs()
            res.append({"step": step, "m0": m0, "qpos": a.qpos.tolist(), "vhi": a.vhi.tolist(), "cend": d.cend.tolist(),
                        "rel_max": e.max().item() / ref.abs().max().item(),
                        "rel_mean": e.mean().item() / ref.abs().mean().item()})
    ok = all(r["rel_max"] <= 2e-2 and r["rel_mean"] <= 5e-3 for r in res)
    out = {"pass": ok, "cases": res, "key": d.kkey, "template": d.fmt.tpl, "key_source": d.key_src}
    del tc, d
    torch.cuda.empty_cache()
    return out
