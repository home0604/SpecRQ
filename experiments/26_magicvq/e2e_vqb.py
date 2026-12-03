"""E11 e2e (opt-in): the reported VQ KV draft in the REAL e2e decode loop, wrapping e2e_real.py like v15_e2e.py (the
e2e_real module's Draft / Attn / tune_plan are replaced by subclasses / wrappers that add one draft kind; every other
config - ar, snapkv<W>, stream<W>, vqpL<k>+r<R>, hyb.. - runs the original code).

Draft kind 'vqb', config name  vqp<tag>b128kvL1+r<R>[:gamma]   (= the tau draft vqp<tag>b128kvL1+r<R>@w4 of
experiments/44_vq_pos/bmu_tau.py with E44_BMU="<tag>:128:KV"; INT4 draft weights come from e2e_real --draft_w4):
  format   d4 K256, 1 stage (2 bit / element), post-RoPE K and V (HF layout), per (layer, K / V, kv-head) one 256 x 4
           codebook shared by the 32 sub-vectors of a head; channel scale sd (static, from the codebook file) and a
           128-token BLOCK MEAN m_b per (layer, K / V, kv-head, block, channel): code = argmin ||(x - m_b) / sd - c||,
           decode (c + m_b / sd) sd. Block 0's mean leaves out the 16 sinks (bmu_tau.block_means skip = 16).
           Codebook file: <OUTROOT>/cb/cb_d8K256x2_post_cn_<tag>.pt, else cb_<tag>.pt (as bmu_tau), d 4, sizes [256].
  storage  codes [L, 2, B*Hkv, Tc, 32] uint8 (the vqgen_l4 plane layout, Tc = T rounded up to 128), block means
           m_b / sd [L, 2, B*Hkv, Tc / 128, 128] fp16, tables fp16 [L, 2, Hkv, 256 * 4], sd / (mu / sd) fp32.
  encode   prefill ('compression', timed by e2e_real as compress_s): every complete 128-token block of the prompt
           [0, 128 floor(P / 128)) -> one fused launch (block mean + standardise + fp32 argmin of |c|^2 - 2 x.c as
           kvtau_common.encode_stages, lowest index on ties; x is standardised with the STORED fp16 block mean, i.e. the
           mean the attention kernel decodes with). Implementation VQB_ENC: cuda (default, csrc/vqb_enc.cu, built like
           the attention extension), v2 (Triton _vqb_enc2), v1 (the first Triton pair; 255 regs + spills, ~20x slower).
           Codes = torch fp32 reference of the same definition, bit-exact (vqb_enc_bench.py). Decode: after each round's acceptance the block that became complete (verified length
           crossed a multiple of 128; at most one per round since gamma + 1 <= 128) is encoded the same way, in the
           round's encode graph (timed by e2e_real as encode_s). cend[b] = 128 floor(verified length / 128) = end of
           the coded region.
  attention (draft step, query position qpos): bf16 sinks [0, 16) + bf16 window [vhi, qpos] from the target cache
           (e2e_kern.bf_partial with the sink index list, as the 'rq' draft) and the VQ kernel over [16, vhi) with
           vhi = min(qpos + 1 - R, cend): experiments/50_vq_cbspace/csrc/vqgen_l4.cuh with the opt-in RG field (per
           sequence device-side query position / range, partials into the shared workspace slots), one LSE combine
           (e2e_kern.combine). CUDA-graph safe (all lengths on device).
  vs tau   tau (teacher-forced fake quant) reads VQ for every position <= qpos - R, with block means over whole blocks
           including teacher-forced tokens of the block that are not yet verified in a real decode. Here a block is
           coded only once all its tokens are verified, so positions in [cend, qpos - R] (at most gamma - 1 of them,
           only in some rounds) are read bf16 instead of VQ; every coded block's mean is the full-block mean as in tau.
Defaults (2026-12): configs/defaults.toml via tools/cfg.py (defaults -> host profile -> env SR_PRESET -> SR_* env):
[kernel] encoder / plan_cache / splits / cuda_home_search / sm_<cc>.key, [paths] cb_dir / vqb_build, [host] cuda_home /
compile_jobs. The env inputs below still win. Resolved config + hash: log line '[vqb] cfg ..' and draft_tune.vqb.cfg.
Kernel config: --vqb_key <l4 key> (any FC is forced to 0, PS must be 0, E0 must be 1; RG 1 is added); default by
device (kernel.sm_90 / kernel.sm_89): sm_90 = the H200 e11px best (AG2 + ACC16), sm_89 = a 4090-legal AG2 + ACC16
analog (NW 8). Split count: tuned per run among --vqb_splits (default kernel.splits = 1 2 4 8 16 32), chunk = range /
splits rounded up to 16 SUB NW tokens.
Build: torch extension under paths.vqb_build = <paths.temp>/e2evqb/build (CUDA_HOME = $VQB_CUDA_HOME, else the first
existing of host.cuda_home and kernel.cuda_home_search = paths.cuda_local, /usr/local/cuda-12.9;
MAX_JOBS = $L4_JOBS or host.compile_jobs = 6); rank 0 first. A synthetic self-test (kernel path vs an fp32
reference of the same codes, ragged B 2) runs on every rank before the model loads; failure aborts.
Plans: env VQB_PLAN_CACHE=<json> pins the tuned attention plans per (device, world, M, B, T, prompt lengths, draft) for
the process and for later processes (cause of A50: per-process verify-plan tuning), see cached_tune.
Usage: torchrun --nproc_per_node N experiments/26_magicvq/e2e_vqb.py <e2e_real args> [--vqb_key KEY]
       [--vqb_splits 1 2 4 ..] --configs ar vqph4o4b128kvL1+r128:6 ...
"""
from __future__ import annotations

import hashlib
import math
import os
import statistics
import sys
import time
from pathlib import Path

import torch
import triton
import triton.language as tl

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
L4DIR = HERE.parent / "50_vq_cbspace"
import e2e_kern as EK  # noqa: E402
import e2e_real as ER  # noqa: E402

from specrq import paths as SP  # noqa: E402  (repo root on sys.path via e2e_real)

CFGM = SP.cfg_module()  # tools/cfg.py
CFG = CFGM.load()
CFG_HASH = CFGM.cfg_hash(CFG)
NL, D, SINKS, BLK = ER.NL, ER.D, ER.SINKS, 128
# per-arch default kernel configs (l4 keys; FC forced 0, RG 1 added): configs/defaults.toml [kernel.sm_90] (H200 e11px
# best, results/E11/c1l4/l4px.json: e11ax AG2 schedule + ACC16) and [kernel.sm_89] (RTX 4090: the H200 schedule with
# NW 8, smem 98,336 B <= 99 KB; the 4090 e11ax best (ax4090) is OC2 RK4 below)
KEYS = {tuple(v["cc"]): v["key"] for k, v in CFG["kernel"].items() if k.startswith("sm_")}
KEY_4090_AX = "D4_LK8_S1_NW8_STG2_SUB2_RK4_RV4_MB128_LD0_LZ1_JS1_IL0_A320_TF1_QP1_RS1_PS0_FC0_SC1_E01_OC2"
OPT = {"key": None, "splits": list(CFG["kernel"]["splits"])}
_L4 = None


def l4mod():
    global _L4
    if _L4 is None:
        sys.path.insert(0, str(L4DIR))
        import l4
        _L4 = l4
    return _L4


def parse_key(k):
    """l4 key -> config dict (FIELDS in order, then the NEWF fields present)"""
    L4 = l4mod()
    names = sorted(L4.FIELDS + L4.NEWF + ("RG",), key=len, reverse=True)
    c = {f: 0 for f in L4.NEWF}
    for tok in k.split("_"):
        for f in names:
            if tok.startswith(f) and tok[len(f):].lstrip("-").isdigit():
                c[f] = int(tok[len(f):])
                break
        else:
            raise ValueError(f"key token {tok!r} of {k}")
    missing = [f for f in L4.FIELDS if f not in c]
    assert not missing, (k, missing)
    return c


def rg_cfg(k):
    c = parse_key(k)
    c["FC"] = 0  # the e2e combine merges the VQ slots with the bf16 window / sink slots
    c["RG"] = 1
    assert c["PS"] == 0 and c["E0"] == 1 and c["SC"] == 1 and c["D"] == 4 and c["LK"] == 8 and c["S"] == 1, k
    return c


def rg_key(c):
    return l4mod().key(c) + "_RG1"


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
    L4 = l4mod()

    def _build():
        d.mkdir(parents=True, exist_ok=True)
        body = ['#include "vqgen_l4.cuh"', "namespace {"]
        for j, c in enumerate(cfgs):
            body.append(f"struct C{j} {{ " + " ".join(f"static constexpr int {f} = {c.get(f, 0)};"
                                                     for f in L4.FIELDS + L4.NEWF + ("RG",)) + " };")
            body.append(f'static vg4::Reg r{j}("{rg_key(c)}", &vg4::launch<C{j}>, &vg4::attr<C{j}>);')
        body.append("}")
        txt = "\n".join(body) + "\n"
        f = d / f"tu_{hashlib.md5(txt.encode()).hexdigest()[:12]}.cu"
        if not f.exists():
            f.write_text(txt)
        return _ce_load(name, [str(L4DIR / "csrc" / "vqgen_l4_main.cpp"), str(f)], [str(L4DIR / "csrc")], d, arch, ch,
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
    src = HERE / "csrc" / "vqb_enc.cu"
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


def kernel_attr(mod, c):
    regs, sm, e, loc = mod.attr(rg_key(c))
    return {"regs": regs, "smem": sm, "local_bytes": loc, "attr_err": e, "smem_l4": l4mod().smem(c)}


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


# ------------------------------------------------------------------------------------------------------- format
def cb_path(tag):
    root = CFG["paths"]["cb_dir"]
    p = os.path.join(root, f"cb_d8K256x2_post_cn_{tag}.pt")
    return p if os.path.exists(p) else os.path.join(root, f"cb_{tag}.pt")


class Fmt:
    """codebook / scales of one tag, this rank's kv-heads"""

    def __init__(self, tag, m):
        self.path = cb_path(tag)
        st = torch.load(self.path, map_location="cpu", weights_only=False)
        assert st["d"] == 4 and st["sizes"] == [256] and st["layout"] == "hf" and st.get("post_rope"), self.path
        assert not st.get("per_pos", False) and st.get("mu") is not None, self.path
        h0, h1 = ER.RANK * m.hkv, (ER.RANK + 1) * m.hkv
        cb = torch.stack([torch.stack([st["cb"][l][kv][0][h0:h1].float() for kv in range(2)]) for l in range(NL)])
        self.cb32 = cb.cuda().contiguous()  # [L, 2, Hkv, 256, 4]
        self.cn = (self.cb32 * self.cb32).sum(-1).contiguous()  # |c|^2 fp32 [L, 2, Hkv, 256] (encode_blocks v2)
        self.tab = cb.half().reshape(NL, 2, m.hkv, 1024).cuda().contiguous()  # fp16 tables (file values are fp16)
        mu = torch.stack([torch.stack([st["mu"][l][kv][h0:h1].float() for kv in range(2)]) for l in range(NL)])
        sd = torch.stack([torch.stack([st["sd"][l][kv][h0:h1].float() for kv in range(2)]) for l in range(NL)])
        self.sd = sd.cuda().contiguous()
        self.mud = (mu / sd).cuda().contiguous()
        self.tabu8 = self.tab.view(torch.uint8)  # [L, 2, Hkv, 2048] bytes
        self.cb_exact_fp16 = all(torch.equal(st["cb"][l][kv][0].half().float(), st["cb"][l][kv][0].float())
                                 for l in range(NL) for kv in range(2))


# -------------------------------------------------------------------------------------------------------- draft
class VQBDraft(ER.Draft):
    def __init__(self, name, m, st, cb):
        if not (name.startswith("vqp") and "b128kvL1+r" in name and not name.startswith("vqpL")):
            super().__init__(name, m, st, cb)
            return
        self.name, self.m, self.st, self.cb = name, m, st, cb
        self.stream = False
        self.kind = "vqb"
        tag = name[3:name.index("b128kvL1+r")]
        self.R = int(name.split("+r")[1])
        assert self.R >= 1
        self.fmt = Fmt(tag, m)
        self.tag = tag
        self.cfg = rg_cfg(OPT["key"])
        self.ext, self.ext_info = build([self.cfg])
        self.kkey = rg_key(self.cfg)
        u = 16 * self.cfg["SUB"] * self.cfg["NW"]
        self.unit = u

    @torch.no_grad()
    def build(self, tc, qlast):
        first = not getattr(self, "_built", False)
        if first and MEM["cfg"] is not None:
            MEM["cfg"]["boundaries"].append(mread("before_build"))
        self._build(tc, qlast)
        if first and MEM["cfg"] is not None:
            MEM["cfg"]["boundaries"].append(mread("after_build"))
        self._built = True

    @torch.no_grad()
    def _build(self, tc, qlast):
        if self.kind != "vqb":
            return super().build(tc, qlast)
        m, st, B, hkv = self.m, self.st, self.st.B, self.m.hkv
        dev = "cuda"
        if not hasattr(self, "codes"):
            self.Tc = -(-st.T // BLK) * BLK
            self.codes = torch.zeros(NL, 2, B * hkv, self.Tc, 32, dtype=torch.uint8, device=dev)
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
        encode_blocks(st.tc, self.codes, self.mb, self.fmt.cb32, self.fmt.sd, self.blo0, self.cend0 // BLK,
                      max(st.P_list) // BLK, self.fmt.cn)

    def on_reset(self):  # e2e_real.run_spec hook (each st.reset()): coded region back to the prompt's blocks
        if self.kind == "vqb":
            self.cend.copy_(self.cend0)

    def enc_round(self, st, gamma):
        """e2e_real.run_spec hook: the per-round encode graph body (after acceptance: st.length = verified length);
        None for the other draft kinds (e2e_real then uses its own encode, if any)"""
        if self.kind != "vqb":
            return None
        nj = gamma // BLK + 2

        def enc_fn():
            torch.div(self.cend, BLK, rounding_mode="floor", out=self.blo)
            torch.div(st.length, BLK, rounding_mode="floor", out=self.bhi)
            encode_blocks(st.tc, self.codes, self.mb, self.fmt.cb32, self.fmt.sd, self.blo, self.bhi, nj, self.fmt.cn)
            torch.mul(self.bhi, BLK, out=self.cend)
        return enc_fn

    def free(self):
        super().free()
        for k in ("codes", "mb", "lo", "cend0", "cend", "blo0", "blo", "bhi"):
            if hasattr(self, k):
                delattr(self, k)

    def nv_max(self, st):
        if self.kind != "vqb":
            return super().nv_max(st)
        return SINKS + self.R + 32, st.Pmax + st.gen + 32

    def vq(self, a, qkv, l):
        """VQ partial of layer l for Attn a: slots [bs, bs + vs) of a.ws"""
        (bs, _), (vs, vch) = a.plan
        OP, MP, LP, _ = a.ws
        f = self.fmt
        self.ext.run_rg(self.kkey, qkv, self.codes[l, 0], self.codes[l, 1], f.tabu8[l, 0], f.tabu8[l, 1], self.m.inv,
                        OP, MP, LP, [f.sd[l, 0], f.mud[l, 0], f.sd[l, 1], f.mud[l, 1]], [self.mb[l, 0], self.mb[l, 1]],
                        a.qpos, self.lo, a.vhi, vch, EK.D_SCALE, vs, a.spt, bs, self.Tc, self.m.hkv,
                        self.st.B * self.m.hkv)


class VQBAttn(ER.Attn):
    def __init__(self, m, st, M, m0=0, draft=None, plan=None):
        import weakref
        _ATTN.append(weakref.ref(self))
        if draft is None or getattr(draft, "kind", None) != "vqb":
            super().__init__(m, st, M, m0, draft, plan)
            return
        assert M == 1, "vqb: draft steps only (M = 1)"
        self.m, self.st, self.M, self.m0, self.d = m, st, M, m0, draft
        B, hkv = st.B, m.hkv
        dev = "cuda"
        self.qpos = torch.zeros(B, dtype=torch.int32, device=dev)
        self.blo = torch.zeros(B, dtype=torch.int32, device=dev)
        self.bhi = torch.zeros(B, dtype=torch.int32, device=dev)
        self.vhi = torch.zeros(B, dtype=torch.int32, device=dev)
        self.out = torch.empty(B * M, m.hq * D, dtype=torch.bfloat16, device=dev)
        self.plan = plan
        (bs, _), (vs, vch) = plan
        assert vch % draft.unit == 0, (vch, draft.unit)
        self.spt = bs + vs
        self.ws = EK.workspace(B, hkv, m.G, M, self.spt)
        self.fi = None

    def prep(self, length):
        if self.d is None or getattr(self.d, "kind", None) != "vqb":
            return super().prep(length)
        torch.add(length, self.m0, out=self.qpos)
        torch.add(self.qpos, 1, out=self.bhi)
        torch.minimum(self.qpos + (1 - self.d.R), self.d.cend, out=self.vhi)
        self.blo.copy_(self.vhi)

    def __call__(self, qkv, l):
        if self.d is None or getattr(self.d, "kind", None) != "vqb":
            return super().__call__(qkv, l)
        m, st, d, M = self.m, self.st, self.d, self.M
        tcl = st.tc[l]
        EK.append_kv(qkv, tcl, m.inv, self.qpos, M, m.hq)
        (bs, bch), _ = self.plan
        EK.bf_partial(qkv, tcl[0], tcl[1], m.inv, self.ws, self.spt, 0, bs, bch, self.blo, self.bhi, self.qpos, M, m.G,
                      d.sinks, d.nsinks)
        d.vq(self, qkv, l)
        return EK.combine(self.ws, self.spt, self.out, st.B, m.hkv, m.G, M)


def vq_candidates(nvq, unit, splits):
    out = set()
    for s in splits:
        ch = -(-(-(-nvq // s)) // unit) * unit
        out.add((-(-nvq // ch), ch))
    return sorted(out)


_orig_tune = ER.tune_plan


def tune_plan(m, st, M, draft, reps=5):
    """e2e_real.tune_plan; for vqb drafts: bf16 candidates as the original, VQ candidates (splits, chunk) from
    --vqb_splits with chunk a multiple of 16 SUB NW; CUDA-graph time of the attention of all layers at the start of
    decode, median of reps (the original protocol)."""
    if draft is None or getattr(draft, "kind", None) != "vqb":
        return _orig_tune(m, st, M, draft, reps)
    import torch.distributed as dist
    from specrq.kvq.kernels import split_plan
    B, hkv = st.B, m.hkv
    nb, nvq = draft.nv_max(st)
    qkv = torch.randn(B * M, (m.hq + 2 * hkv) * D, device="cuda").to(torch.bfloat16) * 0.1
    st.reset()
    draft.on_reset()
    res = {}

    def timeit(plan):
        a = ER.Attn(m, st, M, 0, draft, plan)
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
    bf_c = sorted({split_plan(B, hkv, nb, 64, tp) for tp in (128, 256, 512, 1024, 2048)})
    vq_c = vq_candidates(nvq, draft.unit, OPT["splits"])
    v0 = vq_c[len(vq_c) // 2]
    best = None
    for bp in bf_c:
        t = timeit((bp, v0))
        res[f"bf{bp}"] = t
        if best is None or t < best[0]:
            best = (t, (bp, v0))
    for vp in vq_c:
        if vp == v0:
            continue
        t = timeit((best[1][0], vp))
        res[f"vq{vp}"] = t
        if t < best[0]:
            best = (t, (best[1][0], vp))
    info = {"attn_ms": best[0], "candidates": res, "vqb": {
        "key": draft.kkey, "kernel": kernel_attr(draft.ext, draft.cfg), "build": draft.ext_info, "cb": draft.fmt.path,
        "cb_fp16_exact": draft.fmt.cb_exact_fp16, "R": draft.R, "unit": draft.unit, "splits_tried": OPT["splits"],
        "selftest": SELFTEST, "encoder": dict(ENC, ext=build_enc()[1] if ENC["impl"] == "cuda" else None),
        "cfg": {"hash": CFG_HASH, "resolved": CFG},
        "format": "d4 K256 S1, post-RoPE K/V, 128-token block mean (block 0 w/o 16 sinks), "
        "sinks [0,16) + window [min(qpos+1-R, cend), qpos] bf16, coded region [16, min(qpos+1-R, cend))"}}
    return best[1], info


def _tup(x):
    return tuple(_tup(y) for y in x) if isinstance(x, (list, tuple)) else x


def cached_tune(inner):
    """opt-in (env VQB_PLAN_CACHE=<json path>): attention plans (splits / chunk, or the FlashInfer plan) are tuned once
    per key and then reused, within the process and by later processes with the same key. Cause of A50: the verify
    plan is timing-tuned per config and per process; near-equal candidates (within 1-5 %) were chosen differently in
    two fresh processes of the same shape (B4: verify (13, 2560) vs (9, 3648) at gamma 3), which changes the
    verify numerics, hence near-tie greedy flips, outputs and tau. Key: device, world size, M, B, T, prompt lengths,
    draft name ('target' for the verify / AR forward). Rank 0 decides and broadcasts (all ranks use one plan).
    The tune info gets plan_cache = hit / miss and the key; on a hit the original tune info is returned."""
    path = os.environ.get("VQB_PLAN_CACHE") or CFG["kernel"]["plan_cache"]
    if not path:
        return inner
    import json
    import torch.distributed as dist
    mem = {}
    depth = [0]  # fi_e2e.tune_plan calls e2e_real.tune_plan (= this wrapper) for its own candidates: no caching there

    def tp(m, st, M, draft, reps=5):
        if depth[0]:
            return inner(m, st, M, draft, reps)
        name = "target" if draft is None else draft.name
        key = (f"{torch.cuda.get_device_name()}|ws{dist.get_world_size()}|M{M}|B{st.B}|T{st.T}|"
               f"P{hashlib.md5(str(list(st.P_list)).encode()).hexdigest()[:10]}|{name}")
        hit = mem.get(key)
        if hit is None and ER.RANK == 0 and os.path.exists(path):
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
        if ER.RANK == 0:
            allp = json.load(open(path)) if os.path.exists(path) else {}
            allp[key] = mem[key]
            tmp = f"{path}.tmp{os.getpid()}"
            json.dump(allp, open(tmp, "w"), indent=1, default=str)
            os.replace(tmp, path)
        return plan, dict(info, plan_cache="miss", plan_key=key)
    return tp


# ------------------------------------------------------------------------------------------------------ selftest
SELFTEST = {}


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
    hkv = d.m.hkv
    out = []
    for kv in range(2):
        tab = d.fmt.tab[l, kv].float().view(hkv, 256, 4)
        c = d.codes[l, kv, b * hkv:(b + 1) * hkv, :n].long()  # [Hkv, n, 32]
        x = torch.gather(tab[:, None].expand(-1, n, -1, -1), 2, c[..., None].expand(-1, -1, -1, 4)).reshape(hkv, n, D)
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


def selftest(tag="h4o4", hkv=8, Ps=(1021, 333), gen=64, R=128, seed=0, layer=3):
    """synthetic K / V (codebook mu / sd scale + per-block offsets), ragged B 2, two query positions per sequence
    (start of decode; and after one more block was completed and encoded by the round encoder): draft attention of
    the e2e path vs draft_reference. Pass: max |d| / max |ref| <= 2e-2 (bf16 output; ACC16 f16 P.V) and mean rel
    <= 5e-3."""
    from types import SimpleNamespace
    g = torch.Generator(device="cuda").manual_seed(seed)
    hq = hkv * 4
    m = SimpleNamespace(hq=hq, hkv=hkv, G=4, inv=None)
    m.inv = (1.0 / (500000.0 ** (torch.arange(0, D, 2, device="cuda").float() / D))).contiguous()
    B = len(Ps)
    T = -(-(max(Ps) + gen + 64) // 64) * 64
    tc = torch.empty(NL, 2, B, hkv, T, D, dtype=torch.bfloat16, device="cuda")
    st = SimpleNamespace(B=B, T=T, gen=gen, tc=tc, P_list=list(Ps), Pmax=max(Ps))
    d = VQBDraft.__new__(VQBDraft)
    d.name, d.m, d.st, d.cb, d.stream, d.kind, d.R, d.tag = f"vqp{tag}b128kvL1+r{R}", m, st, None, False, "vqb", R, tag
    rank0 = ER.RANK
    ER.RANK = 0
    try:
        d.fmt = Fmt(tag, m)
    finally:
        ER.RANK = rank0
    d.cfg = rg_cfg(OPT["key"])
    d.ext, d.ext_info = build([d.cfg])
    d.kkey = rg_key(d.cfg)
    d.unit = 16 * d.cfg["SUB"] * d.cfg["NW"]
    mu = d.fmt.mud * d.fmt.sd
    nblk = T // BLK + 1
    for b in range(B):
        off = torch.randn(NL, 2, hkv, nblk, D, device="cuda", generator=g) * 0.5 * d.fmt.sd[:, :, :, None]
        x = mu[:, :, :, None] + d.fmt.sd[:, :, :, None] * torch.randn(NL, 2, hkv, T, D, device="cuda", generator=g)
        x = x + off.repeat_interleave(BLK, 3)[:, :, :, :T]
        tc[:, :, b] = x.to(torch.bfloat16)
    d.build(tc, None)
    res = []
    for step in range(2):
        if step == 1:  # advance sequence lengths past the next block boundary and run the round encoder
            length = torch.tensor([(P // BLK + 1) * BLK + 5 for P in Ps], device="cuda", dtype=torch.int32)
            st.length = length
            d.enc_round(st, 6)()
        else:
            length = torch.tensor(list(Ps), device="cuda", dtype=torch.int32)
        for m0 in (0, 5):
            nvq = max(Ps) + gen
            vp = vq_candidates(nvq, d.unit, [4])[0]
            from specrq.kvq.kernels import split_plan
            bp = split_plan(B, hkv, SINKS + R + 32, 64, 256)
            a = VQBAttn(m, st, 1, m0, d, (bp, vp))
            a.prep(length)
            qkv = (torch.randn(B, (hq + 2 * hkv) * D, device="cuda", generator=g) * 0.5).to(torch.bfloat16)
            o = a(qkv, layer).float()
            ref = draft_reference(d, st, a, qkv, layer, Ps)
            e = (o - ref).abs()
            res.append({"step": step, "m0": m0, "qpos": a.qpos.tolist(), "vhi": a.vhi.tolist(), "cend": d.cend.tolist(),
                        "rel_max": e.max().item() / ref.abs().max().item(),
                        "rel_mean": e.mean().item() / ref.abs().mean().item()})
    ok = all(r["rel_max"] <= 2e-2 and r["rel_mean"] <= 5e-3 for r in res)
    out = {"pass": ok, "cases": res, "key": d.kkey}
    del tc, d
    torch.cuda.empty_cache()
    return out


# ------------------------------------------------------------------------------------------------------ memory
# HBM breakdown (supervisor 11-30): allocator reads (memory_allocated / reserved / max_memory_allocated, after a device
# sync) at fixed boundaries, all outside the timed decode loops, plus theoretical sizes from tensor shapes. Output:
# r["mem"] of every config (AR included), with the process-level boundaries repeated in each. Boundaries:
#   process : after_target_weights (e2e_real.Shard), after_draft_int4 (e2e_w4.W4), after_kv_alloc (State: target bf16
#             cache [L, 2, B, Hkv, T, D] allocated), after_prefill (State.set_prompts, called right after the prefill loop)
#   config  : before_build / after_build (first Draft.build call = the draft cache allocation + prefill encode or SnapKV
#             selection), after_capture:<graph> (every CUDA-graph capture: draft / verify / accept / encode graphs; the
#             AR graph; includes the Attn workspaces and the graph pools; tune_plan runs before the captures and frees
#             its own objects), end (after the timed reps).
#   peaks   : peak_pre_capture = max allocated from the config start through the last capture (tune_plan, capture
#             warm-ups), peak_decode = max allocated over the timed reps only (the peak counter is reset after each
#             capture; e2e_real's r["peak_GiB"] keeps its meaning = the max of both, via PeakDict).
GIB = 2 ** 30
MEM = {"process": [], "theory": {}, "cfg": None}
_ATTN = []  # weakrefs to Attn objects (workspace bytes alive at capture time)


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
    k = d.kind
    t = {"kind": k}
    if k == "vqb":
        f = d.fmt
        t.update(codes_GiB=tbytes(d.codes) / GIB, block_means_GiB=tbytes(d.mb) / GIB,
                 tables_fp16_GiB=tbytes(f.tab) / GIB, scales_fp32_GiB=tbytes(f.sd, f.mud) / GIB,
                 encode_cb_fp32_GiB=tbytes(f.cb32) / GIB, sink_idx_GiB=tbytes(d.sinks, d.nsinks, d.lo) / GIB,
                 state_GiB=tbytes(d.cend0, d.cend, d.blo0, d.blo, d.bhi) / GIB,
                 window="0 (sinks / window read from the target bf16 cache)")
        t["bits_per_elem_codes"] = 8 * tbytes(d.codes) / (d.codes.shape[0] * 2 * d.codes.shape[2] * d.Tc * 128)
    elif k in ("snapkv", "hyb"):
        t.update(idx_GiB=tbytes(getattr(d, "idx", None), getattr(d, "nidx", None)) / GIB,
                 vq_codes_GiB=tbytes(getattr(d, "codes", None), getattr(d, "ncomp", None), getattr(d, "src", None)) / GIB,
                 window="0 (selected tokens / window read from the target bf16 cache)")
    elif k == "rq":
        t.update(codes_GiB=tbytes(d.codes) / GIB, codebooks_GiB=tbytes(d.cb.f32, d.cb.bf, d.cb.mu, d.cb.sd) / GIB,
                 window="0 (sinks / window read from the target bf16 cache)")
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
    global SELFTEST
    argv = sys.argv
    if "--vqb_key" in argv:
        i = argv.index("--vqb_key")
        OPT["key"] = argv[i + 1]
        del argv[i:i + 2]
    if "--vqb_splits" in argv:
        i = argv.index("--vqb_splits")
        j = i + 1
        while j < len(argv) and argv[j].isdigit():
            j += 1
        OPT["splits"] = [int(x) for x in argv[i + 1:j]]
        del argv[i:j]
    ER.Draft = VQBDraft
    ER.Attn = VQBAttn
    ER.tune_plan = cached_tune(tune_plan)
    orig_shard = ER.Shard

    class ShardST(orig_shard):  # selftest before the model weights load (after process-group init)
        def __init__(self):
            global SELFTEST
            torch.cuda.set_device(ER.RANK)
            if OPT["key"] is None:
                OPT["key"] = KEYS[tuple(torch.cuda.get_device_capability())]
            ER.log(f"[vqb] cfg {CFG_HASH} profile {CFG['_meta']['profile']} preset {CFG['_meta']['preset']} "
                   f"key {OPT['key']} enc {ENC['impl']} plan_cache {os.environ.get('VQB_PLAN_CACHE') or CFG['kernel']['plan_cache'] or '-'}")
            t0 = time.time()
            SELFTEST = selftest()
            SELFTEST["sec"] = round(time.time() - t0, 1)
            ER.log(f"[vqb] selftest {'PASS' if SELFTEST['pass'] else 'FAIL'} key {SELFTEST['key']}: "
                   + "; ".join(f"q{c['qpos']} vhi{c['vhi']} rel {c['rel_max']:.2e}/{c['rel_mean']:.2e}"
                               for c in SELFTEST["cases"]))
            assert SELFTEST["pass"], SELFTEST
            super().__init__()
    ER.Shard = ShardST

    class ShardM(ShardST):
        def __init__(self):
            super().__init__()
            MEM["process"].append(mread("after_target_weights"))
            MEM["theory"]["target_weights_GiB"] = (sum(tbytes(*L.values()) for L in self.layers)
                                                   + tbytes(self.embed, self.lm_head, self.norm, self.inv)) / GIB
    ER.Shard = ShardM
    import e2e_w4

    class W4M(e2e_w4.W4):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            MEM["process"].append(mread("after_draft_int4"))
            MEM["theory"]["draft_int4_GiB"] = self.gib
    e2e_w4.W4 = W4M

    class StateM(ER.State):
        def __init__(self, m, B, T, gen, gmax):
            super().__init__(m, B, T, gen, gmax)
            MEM["process"].append(mread("after_kv_alloc"))
            MEM["theory"]["target_kv_bf16_GiB"] = tbytes(self.tc) / GIB
            MEM["theory"]["kv_shape"] = list(self.tc.shape)

        def set_prompts(self, P_list, g0):
            super().set_prompts(P_list, g0)
            MEM["process"].append(mread("after_prefill", P=list(P_list)))
    ER.State = StateM
    orig_capture, orig_run_spec, orig_run_ar = ER.capture, ER.run_spec, ER.run_ar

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
    ER.capture, ER.run_spec, ER.run_ar = capture, run_spec, run_ar

    class DraftM(VQBDraft):  # config memory record starts before the draft cache is allocated
        def __init__(self, name, m, st, cb):
            cfg_mem_begin("draft")
            super().__init__(name, m, st, cb)
    ER.Draft = DraftM
    ER.main()


if __name__ == "__main__":
    main()
