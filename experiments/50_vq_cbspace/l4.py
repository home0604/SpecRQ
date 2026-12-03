"""E11 C1 Level 4 driver (SEARCH_SPACE.md §9): csrc/vqgen_l4.cuh over the five templates and 8 workloads (ctx 32k /
128k x B 1 / 2 / 4 / 8), K1 accounting as l2.py (partial kernel + split combine, CUDA graph over R cache copies > 3 x L2,
median of reps, µs per layer). All Level 4 numbers with the real-format costs on (SC scale folding, E0 128-token block
mean) unless a row says otherwise. Accuracy: every instance vs an fp32 reference over the dequantised dummy K / V with
the same scales and block means (ctx 37 / 1000 / 30000), rel <= 5e-3, two runs bit-identical; only passing instances
are timed. Per-split times are kept (E2a: splits 1 .. 64).
Stages:
  sel     greedy forward selection of the E1 elements (and E0b vs E0a) per template from its Level 2 best (B4 128k search): round 1 =
          base, each element alone, all on; then best + each remaining element, until no gain > 0.5 % of the geometric
          mean over the 8 workloads (best split each)
  cross   the selected E1 set x E2b (PS 0 / 1) x E2c (FC 0 / 1) x Level 2 knobs +- one step (NW 4 / 8 / 16, STG,
          SUB, replicas x2 / /2, register cap)
  confirm (fresh process, run twice) per (template, workload) the best instance of sel + cross, the Level 4 base
          (= Level 2 best + format costs), and for d4 K256 the format pairs (SC 0 E0 0 / SC 1 E0 0 / SC 1 E0 1)
  real    E3: each template's best (geo-mean) on real codes (cb_h4o4 for d4 K256, km_* for the others) of 128k
          syn_quote K / V, layers 0 / 15 / 31 (l4_dump_kv.py), vs dummy codes, at the 8 workloads
Stages added 2026-11-30 (e11ax; new kernel fields AG / KL / OC / AB, vqgen_l4.cuh header; keys of the old fields are
unchanged, a new field enters the key only when it is non-zero):
  ax        the d4 templates' Level 4 best schedules (--prev: confirm jsons with best_per_wl) x the new axes: AG 1 / 2,
            KL, OC (2 / 3 / 4 resident blocks per SM with the register cap and smem fitted), crossed with NW / STG
  axconfirm (fresh process, run twice) per (template, workload) the best of the ax rows and the old best (--prev: the
            ax search json, then the old confirm jsons)
  axab      AB 0-4 ablation (timing only, outputs wrong by design, recorded as us_ab, never as us) of the old and the
            new best per template at --ab_wl (default 128k B4) (--prev: axconfirm json, then the old confirm jsons)
  axcheck   correctness of every ax instance (--prev: the ax search json, or --cfgs): the dummy-code check, real codes
            (--real_dir, l4_dump_kv.py output; d4 K256 = cb_h4o4) vs the fp32 reference, and bit-identity of the output
            with the same schedule at AG 0 / KL 0 / OC 0
Stages added 2026-11-30 (e11px; new kernel fields CB8 / ACC16 / QS, vqgen_l4.cuh header; precision axes CB8 / ACC16 are
validated against an emulated fp32 reference (fp8 tables, CB8 2 also fp8 q) and their error vs the exact fp32 reference
(fp16 tables, fp32 q) is recorded as rel_exact / mrel_exact; QS is exact):
  px        precision / register axes around the d4 templates' e11ax best (--prev: an axconfirm json with best_per_wl_ax,
            then the Level 4 confirm jsons; centres fall back to the old best per workload): CB8 1 / 2, ACC16, QS and their
            combinations, alone and with OC (NW 16 OC 2, NW 8 OC 2 / 3 / 4, NW 4 OC 6 / 8, register cap fitted) and the
            smem fixes needed for OC (replicas / 2, SUB 1, LD 1)
  pxconfirm (fresh process, run twice) per (template, workload) the best of the px rows, the best exact row (no CB8 /
            ACC16) of the same search and the previous best (--prev: px search json, then the axconfirm / confirm jsons)
  pxcheck   correctness of every px instance (--prev: px search json, or --cfgs): dummy codes vs the emulated and the
            exact reference, real codes (--real_dir) max / mean relative error vs both, the VQ error itself (exact bf16
            K / V vs the fp16-table VQ, same q) for scale, and bit-identity of QS 1 with QS 0
Options: --arch (9.0 default; 8.9 = RTX 4090: build suffix _sm89 and the per-arch smem / thread limits)
Usage (EMPTY GPU, env nestvq_fi): python l4.py --stage sel --out l4_sel.json"""
import argparse
import hashlib
import itertools
import json
import math
import os
import statistics
import sys
import time
import traceback
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import l2 as L2  # noqa: E402  (make_tables / make_codes / dequant / gtime; Level 2 code unchanged)
from specrq import paths as SP  # noqa: E402  (repo root on sys.path via l2)

KH, K = L2.KH, L2.K
FIELDS = ("D", "LK", "S", "NW", "STG", "SUB", "RK", "RV", "MB", "LD", "LZ", "JS", "IL", "A32", "TF", "QP", "RS", "PS",
          "FC", "SC", "E0")
NEWF = ("AG", "KL", "OC", "AB", "CB8", "ACC16", "QS", "LK2")  # e11ax / e11px fields: default 0, in the key only when non-zero
# LK2 (12-02, d4k16): log2 K of stage 2 (0 = LK; vqgen_l4.cuh). Emitted into the config struct only when non-zero, so the
# generated sources of every other config are unchanged. Codes stay byte-aligned (stage-2 code values < 2^LK2), tables
# [Hkv][K + K2][d] (l2.py tent / toff).
PXF = ("CB8", "ACC16")  # precision axes (outputs differ from the fp16 path by design; QS is exact)
E1 = ("LD", "LZ", "JS", "IL", "A32", "TF", "QP", "RS")
SELX = E1 + ("E0B",)  # greedy elements: E1a-h and E0b (E0 = 2: block-mean scores from a prologue matvec)
HKV, G, M, D = 8, 4, 1, 128
TPL = {"d4 K256": (4, 8, 1), "d4 K128": (4, 7, 1), "d4 K64": (4, 6, 1), "R2 d8 K256 S2": (8, 8, 2),
       "P0 d8 K256": (8, 8, 1)}
# Level 2 best per template at 128k B4 (search json, name in that json)
L2SRC = {"d4 K256": ("l2x_search.json", "P12 d4 K256"), "d4 K128": ("l2x_search.json", "P13 d4 K128"),
         "d4 K64": ("l2_search.json", "d4 K64"), "R2 d8 K256 S2": ("l2x_search.json", "R2 d8 K256 S2"),
         "P0 d8 K256": ("l2_search.json", "P0 d8 K256")}
REAL_CB = {"d4 K256": "h4o4", "d4 K128": "km_p13", "d4 K64": "km_p6", "R2 d8 K256 S2": "km_r2", "P0 d8 K256": "km_p0"}
WL = [(n, b) for n in (32768, 131072) for b in (1, 2, 4, 8)]
SPLITS = [1, 2, 4, 8, 16, 32, 64]
RAW = HERE.parent.parent / "results" / "E10" / "vq_cbspace" / "raw"


def key(c):
    return "_".join(f"{f}{c[f]}" for f in FIELDS) + "".join(f"_{f}{c[f]}" for f in NEWF if c.get(f, 0))


ARCH = "9.0"
# per-arch limits: max dynamic smem per block, smem per SM (blocks also take 1 KB reserved each), threads / blocks per SM
LIM = {"9.0": dict(blk=227 * 1024, sm=228 * 1024, thr=2048, nblk=32),
       "8.9": dict(blk=99 * 1024, sm=100 * 1024, thr=1536, nblk=24),
       "8.0": dict(blk=163 * 1024, sm=164 * 1024, thr=2048, nblk=32)}


def occ_cap(nw, oc):
    """register cap per thread for oc resident blocks of nw warps (64 K registers per SM, 8-register granularity)"""
    return min(255, (65536 // (oc * nw * 32)) // 8 * 8)


def l2c(c):  # the Level 2 helpers' view of a config (LK2: compact tables / offsets as l2.py)
    return dict(D=c["D"], LK=c["LK"], S=c["S"], F=0, P=0, LK2=c.get("LK2", 0), HB=1, SH=0, SW=0)


def k2(c):
    """stage-2 K (LK2 opt-in; = K otherwise)"""
    return 1 << (c.get("LK2", 0) or c["LK"])


def tab_bytes(c):
    """table smem bytes of both sides (vqgen_l4.cuh VL::TK1 + TV1, before the 16-byte rounding)"""
    K_ = 1 << c["LK"]
    if c.get("AG", 0) == 2:  # interleaved K / V rows of 256 B, stage stride 64 KB
        return (c["S"] - 1) * 65536 + (k2(c) if c["S"] == 2 else K_) * 256
    return (K_ + (c["S"] - 1) * k2(c)) * ebytes(c) * (c["RK"] + c["RV"])


def ebytes(c):
    return (1 if c.get("CB8", 0) else 2) * c["D"]  # stored entry bytes (CB8: e4m3)


def smem(c):
    r0 = tab_bytes(c)
    if c.get("AG", 0) != 2:
        r0 = (r0 + 15) // 16 * 16
    cbt = 128 // c["D"]
    ring = 0 if c["LD"] else c["NW"] * c["STG"] * 2 * c["S"] * 16 * c["SUB"] * cbt
    rstr = 157 if c["RS"] else 128
    merge = c["NW"] * (4 * rstr + 8) * 4
    qb = 4 * 128 * 4 if (c["QP"] or c["E0"]) else 0
    reg = max(ring, merge, qb)
    base = r0 + (reg + 15) // 16 * 16 + 32
    if any(c.get(f, 0) for f in ("CB8", "ACC16", "QS")):  # e11px region (vqgen_l4.cuh VL::EXT_END)
        nh = c["D"] // 2
        nqf = 8 if c.get("CB8", 0) == 2 else (128 // c["D"] // 4) * (nh // 2) * 2
        ext = (nqf * 32 * 4 if c.get("QS", 0) else 0) + (4 * 128 * 4 if c.get("QS", 0) and c["E0"] == 1 else 0)
        base = (base + ext + 15) // 16 * 16
    return base + (16 * 1028 if c["E0"] == 2 else 0)  # E0b: worst case (splits 1, 128k)


def rcap(c):
    return {4: 32, 8: 16, 16: 8}[ebytes(c)]  # conflict-free replica cap (4-byte entries: 32, 8-byte: 16, 16-byte: 8)


def norm(c):
    c = dict(c)
    if c["SUB"] == 1:
        c["JS"] = 0
    if c["LD"]:
        c["STG"] = 2  # no ring: the pipeline depth is unused
    if not c.get("AG", 0) and c.get("KL", 0):
        c["KL"] = 0  # KL only with AG >= 1
    if c.get("OC", 0):
        c["MB"] = min(c["MB"], occ_cap(c["NW"], c["OC"]))
    if any(c.get(f, 0) for f in NEWF):  # 64 K registers per block (NW 16 x MB 255 fails to launch, l4 cross)
        c["MB"] = min(c["MB"], occ_cap(c["NW"], 1))
    return c


def ok(c):
    if ARCH == "9.0" and not any(c.get(f, 0) for f in NEWF):
        return smem(c) <= 227 * 1024 and c["RK"] >= 1 and c["RV"] >= 1  # the Level 4 rule, unchanged
    lim = LIM[ARCH]
    if not (smem(c) <= lim["blk"] and c["RK"] >= 1 and c["RV"] >= 1):
        return False
    if c.get("AG", 0) == 2 and not (c["RK"] * ebytes(c) == 128 and c["RV"] * ebytes(c) == 128):
        return False
    if c.get("CB8", 0) and ARCH == "8.0":  # e4m3 conversion / mma need sm_89+
        return False
    if any(c.get(f, 0) for f in ("CB8", "ACC16", "QS")) and c.get("AB", 0):
        return False
    oc = c.get("OC", 0)
    if oc:
        # E0b smem is sized at run time (16 B per 128-token block of the chunk): smem(c) books the worst case (splits 1
        # at 128k); the OC fit books chunks <= 16k tokens (splits >= 8 at 128k). A larger chunk only lowers the blocks
        # per SM at that split count (still correct).
        sm_oc = smem(c) - (16 * 1028 - 16 * 130 if c["E0"] == 2 else 0)
        if oc * (sm_oc + 1024) > lim["sm"] or oc * c["NW"] * 32 > lim["thr"] or oc > lim["nblk"]:
            return False
        if c["MB"] > occ_cap(c["NW"], oc):
            return False
    return True


def build(cfgs, name, per=3, jobs=22):
    from torch.utils.cpp_extension import load
    os.environ.setdefault("CUDA_HOME", "/usr/local/cuda-12.9")
    os.environ.setdefault("CC", "/usr/bin/gcc-11")
    os.environ.setdefault("CXX", "/usr/bin/g++-11")
    os.environ["TORCH_CUDA_ARCH_LIST"] = ARCH
    os.environ["MAX_JOBS"] = os.environ.get("L4_JOBS", str(jobs))  # opt-in cap (e.g. 6: user rule 2026-11-30)
    if ARCH != "9.0":  # separate build dir / module name per arch (the 9.0 path is unchanged)
        name = f"{name}_sm{ARCH.replace('.', '')}"
    d = Path(SP.get("l4_gen")) / name
    d.mkdir(parents=True, exist_ok=True)
    srcs = [str(HERE / "csrc" / "vqgen_l4_main.cpp")]
    for i in range(0, len(cfgs), per):
        body = ['#include "vqgen_l4.cuh"', "namespace {"]
        for j, c in enumerate(cfgs[i:i + per]):
            c = dict({f: 0 for f in NEWF}, **c)
            body.append(f"struct C{j} {{ " + " ".join(f"static constexpr int {f} = {c[f]};" for f in FIELDS + NEWF
                                                      if f != "LK2" or c[f]) + " };")
            body.append(f'static vg4::Reg r{j}("{key(c)}", &vg4::launch<C{j}>, &vg4::attr<C{j}>);')
        body.append("}")
        txt = "\n".join(body) + "\n"
        f = d / f"tu_{hashlib.md5(txt.encode()).hexdigest()[:12]}.cu"
        if not f.exists():
            f.write_text(txt)
        srcs.append(str(f))
    return load(f"c1_l4_{name}", srcs, extra_include_paths=[str(HERE / "csrc")],
                extra_cuda_cflags=["-O3", "-lineinfo", "--use_fast_math", "-ccbin", "/usr/bin/g++-11"],
                build_directory=str(d), verbose=False)


# ------------------------------------------------------------------------------------------------ data
def make_codes(lc, Bc, T, g, dev):
    """L2.make_codes, except with LK2 the stage-2 codes stay one byte per code (values < 2^LK2; L2 packs K <= 16 codes two
    per byte, vqgen_l4 reads bytes). Without LK2 it is L2.make_codes itself (same generator draws)."""
    if not lc.get("LK2", 0):
        return L2.make_codes(lc, Bc, T, g, dev)
    p, v = L2.make_codes(dict(lc, LK2=0), Bc, T, g, dev)  # 8-bit planes, values < K
    v = [v[0]] + [x % (1 << lc["LK2"]) for x in v[1:]]
    return torch.cat([x.to(torch.uint8).reshape(-1) for x in v]).contiguous(), v


class Case:
    """dummy (or real: codes / tables / scales / block means given) K / V of one template, Bc sequences, T tokens,
    R copies (codes and block means per copy)."""

    def __init__(self, c, Bc, T, R, seed=0, dev="cuda", real=None):
        g = torch.Generator(device=dev).manual_seed(seed)
        lc = l2c(c)
        self.Bc, self.T, self.R = Bc, T, R
        if real is None:
            self.kt, self.ktf = L2.make_tables(lc, g, dev)
            self.vt, self.vtf = L2.make_tables(lc, g, dev)
            self.kp, self.kv, self.vp, self.vv = [], [], [], []
            for _ in range(R):
                p, v = make_codes(lc, Bc, T, g, dev)
                self.kp.append(p); self.kv.append(v)  # noqa: E702
                p, v = make_codes(lc, Bc, T, g, dev)
                self.vp.append(p); self.vv.append(v)  # noqa: E702
            u = lambda lo, hi: lo + (hi - lo) * torch.rand(HKV, D, device=dev, generator=g)  # noqa: E731
            self.fs = [u(0.5, 1.5), u(-0.5, 0.5), u(0.5, 1.5), u(-0.5, 0.5)]  # SDK, MUK' (mu / sd), SDV, MUV'
            nb = T // 128
            self.mb = [[(0.4 * torch.randn(Bc * HKV, nb, D, device=dev, generator=g)).half() for _ in range(2)]
                       for _ in range(R)]  # per copy: MBK', MBV' (m_b / sd)
        else:
            self.kt, self.vt, self.kp, self.vp, self.fs, self.mb = (real[x] for x in ("kt", "vt", "kp", "vp", "fs", "mb"))
            self.kv = self.vv = None
        self.qkv = (torch.randn(Bc, (HKV * G + 2 * HKV) * D, device=dev, generator=g) * 0.5).to(torch.bfloat16)
        self.inv = K.inv_freq_llama(D, device=dev)
        self.cnt = torch.zeros(Bc * HKV, dtype=torch.int32, device=dev)
        self.none = torch.empty(0, device=dev)
        self.none_h, self.none_i = self.none.half(), self.none.int()
        self.f8 = None

    def fp8(self):
        """CB8: e4m3 copies of the fp16 tables, one power-of-two scale per (KV head, side) over all stages, sc =
        2^(ceil(log2 amax) - 4), so the stored values are <= 16 in magnitude (f16-safe for ACC16; relative e4m3 precision is
        the same as with amax -> 448 above 2^-10 amax, and multiplying by sc is exact); returns
        (kt8 bytes, vt8 bytes, CBS fp32 [Hkv][2] (K, V), dequantised fp32 tables [Hkv, S K d] K, V, table stats)."""
        if self.f8 is None:
            out, st = [], {}
            for nm_, t in (("K", self.kt), ("V", self.vt)):
                x = t.view(torch.float16).view(HKV, -1).float()
                sc = torch.exp2(torch.ceil(torch.log2(x.abs().amax(1).clamp(min=1e-30))) - 4)
                q = (x / sc[:, None]).to(torch.float8_e4m3fn)
                deq = q.float() * sc[:, None]
                err = deq - x
                st[nm_] = dict(rel_rms=(err.pow(2).sum() / x.pow(2).sum()).sqrt().item(),
                               rel_max=(err.abs().max() / x.abs().max()).item(),
                               rel_rms_per_head_max=((err.pow(2).sum(1) / x.pow(2).sum(1)).sqrt().max().item()))
                out.append((q.view(torch.uint8).contiguous(), sc, deq))
            cbs = torch.stack([out[0][1], out[1][1]], 1).reshape(-1).float().contiguous()
            self.f8 = (out[0][0], out[1][0], cbs, out[0][2], out[1][2], st)
        return self.f8

    def ref(self, c, ctx):
        Kd = L2.dequant(l2c(c), self.kv[0], self.ktf, self.Bc, self.T)  # [Bc, Hkv, T, 128]
        Vd = L2.dequant(l2c(c), self.vv[0], self.vtf, self.Bc, self.T)
        if c["SC"]:
            sdk, muk, sdv, muv = (x[None, :, None, :] for x in self.fs)
            if c["E0"]:
                mbk, mbv = (x.float().view(self.Bc, HKV, -1, 1, D).expand(-1, -1, -1, 128, -1).reshape(self.Bc, HKV, -1, D)
                            for x in self.mb[0])
                Kd, Vd = (Kd + mbk) * sdk, (Vd + mbv) * sdv
            else:
                Kd, Vd = (Kd + muk) * sdk, (Vd + muv) * sdv
        elif c["E0"]:
            raise ValueError("E0 needs SC")
        return K.ref_attention(self.qkv, Kd, Vd, ctx, M, HKV, G, self.inv).float()


def plan(c, n, splits):
    u = 16 * c["SUB"] * c["NW"]
    if c["E0"] == 2:
        u = max(u, 128)  # E0b: chunk aligned to the 128-token blocks
    chunk = -(-(-(-n // splits)) // u) * u
    return -(-n // chunk), chunk


def call(mod, c, cs, r, ctx, ws, spt, chunk, out):
    OP, MP, LP, BM = ws
    fs = cs.fs if c["SC"] else [cs.none] * 4
    mb = cs.mb[r] if c["E0"] else [cs.none_h] * 2
    kt, vt = cs.kt, cs.vt
    if c.get("CB8", 0):  # e4m3 tables + their scales (5th fs entry)
        kt, vt, cbs = cs.fp8()[:3]
        fs = list(fs) + [cbs]
    if c["FC"]:
        mod.run(key(c), cs.qkv, cs.kp[r], cs.vp[r], kt, vt, cs.inv, OP, MP, LP, fs, mb, out, cs.cnt, ctx, chunk,
                D ** -0.5 * K.LOG2E, spt, cs.T, HKV, cs.Bc * HKV)
    else:
        mod.run(key(c), cs.qkv, cs.kp[r], cs.vp[r], kt, vt, cs.inv, OP, MP, LP, fs, mb, cs.none, cs.none_i,
                ctx, chunk, D ** -0.5 * K.LOG2E, spt, cs.T, HKV, cs.Bc * HKV)
        KH.combine(ws, spt, out, cs.Bc, HKV, G, M, D)


CASES = ((2, 1000, None), (1, 37, None), (1, 30000, 2), (1, 30000, 1))


def is_px(c):
    return any(c.get(f, 0) for f in PXF)


def pref(c, cs, ctx, emu, kcb=None, vcb=None):
    """fp32 reference attention of instance c on case cs, written as score = u . Kcb + q' . add_K (u = q sd_K, the part
    the kernel takes through the codebook; add = block means (E0) or mu / sd (SC)), output = p . (Vcb + add_V) sd_V.
    emu: the kernel's precision (CB8: fp8-dequantised tables; CB8 2: u in e4m3 with a per-(sequence, q-head) scale
    amax / 448). kcb / vcb: [Bc, Hkv, T, 128] codebook parts (real codes); default the dummy codes of cs."""
    Bc, T = cs.Bc, cs.T
    if kcb is None:
        if emu and c.get("CB8", 0):
            ktf, vtf = (x.view(HKV, -1, c["D"]) for x in cs.fp8()[3:5])
        else:
            ktf, vtf = cs.ktf, cs.vtf
        kcb = L2.dequant(l2c(c), cs.kv[0], ktf, Bc, T)
        vcb = L2.dequant(l2c(c), cs.vv[0], vtf, Bc, T)
    n = ctx + 1
    kcb, vcb = kcb[:, :, :n].float(), vcb[:, :, :n].float()
    if c["SC"]:
        sdk, sdv = cs.fs[0][None, :, None, :], cs.fs[2][None, :, None, :]
        if c["E0"]:
            ak, av = (x.float().view(Bc, HKV, -1, 1, D).expand(-1, -1, -1, 128, -1).reshape(Bc, HKV, -1, D)[:, :, :n]
                      for x in cs.mb[0])
        else:
            ak, av = cs.fs[1][None, :, None, :].expand(Bc, -1, n, -1), cs.fs[3][None, :, None, :].expand(Bc, -1, n, -1)
    else:
        sdk = sdv = torch.ones(1, HKV, 1, D, device=kcb.device)
        ak = av = torch.zeros(1, HKV, 1, D, device=kcb.device)
    Hq = HKV * G
    q = cs.qkv[:, :Hq * D].float().view(Bc, 1, Hq, D)
    pos = torch.full((Bc, 1, Hq), ctx, device=q.device)
    q = K.ref_rope(q, pos, cs.inv).to(torch.bfloat16).float()[:, 0]  # [Bc, Hq, D]
    u = q * sdk[:, :, 0].repeat_interleave(G, 1)
    uq = u
    if emu and c.get("CB8", 0) == 2:
        sc = (u.abs().amax(-1, keepdim=True) / 448.0).clamp(min=1e-30)
        uq = (u / sc).to(torch.float8_e4m3fn).float() * sc
    rk = lambda x: x.expand(Bc, -1, n, -1).repeat_interleave(G, 1)  # noqa: E731
    s = (torch.einsum("bhd,bhtd->bht", uq, kcb.repeat_interleave(G, 1)) + torch.einsum("bhd,bhtd->bht", u, rk(ak)))
    p = torch.softmax(s * D ** -0.5, -1)
    vd = (vcb + av.expand(Bc, -1, n, -1)) * sdv
    return torch.einsum("bht,bhtd->bhd", p, vd.repeat_interleave(G, 1)).reshape(Bc, Hq * D)


def relerr(o, ref):
    """(max |d| / max |ref|, mean |d| / mean |ref|)"""
    d = (o - ref).abs()
    return d.max().item() / ref.abs().max().item(), d.mean().item() / ref.abs().mean().item()


CHK = {}  # key -> px check details (rel_exact / mrel_exact / rel_emu / mrel_emu, worst over CASES)


def check(mod, c):
    if is_px(c):
        return check_px(mod, c)
    worst, det = 0.0, True
    for Bc, ctx, sp in CASES:
        T = -(-(ctx + 1 + 8) // 256) * 256
        cs = Case(c, Bc, T, 1, seed=ctx)
        ref = cs.ref(c, ctx)
        sp = sp or max(1, -(-(ctx + 1) // 256))
        spt, chunk = plan(c, ctx + 1, sp)
        ws = K.attn_workspace(Bc, HKV, G, M, spt)
        outs = []
        for _ in range(2):
            out = torch.empty(Bc * M, HKV * G * D, device="cuda", dtype=torch.float32)
            call(mod, c, cs, 0, ctx, ws, spt, chunk, out)
            outs.append(out.clone())
        torch.cuda.synchronize()
        err = (outs[0] - ref).abs().max().item() / ref.abs().max().item()
        worst = max(worst, err if math.isfinite(err) else float("inf"))
        det = det and bool(torch.equal(outs[0], outs[1]))
    return worst, det


def check_px(mod, c):
    """precision axes: validity = max rel error vs the emulated reference (pref emu) <= tol, two runs bit-identical; the
    error vs the exact reference is the precision cost (CHK[key])."""
    d = dict(rel_emu=0.0, mrel_emu=0.0, rel_exact=0.0, mrel_exact=0.0)
    det = True
    for Bc, ctx, sp in CASES:
        T = -(-(ctx + 1 + 8) // 256) * 256
        cs = Case(c, Bc, T, 1, seed=ctx)
        sp = sp or max(1, -(-(ctx + 1) // 256))
        spt, chunk = plan(c, ctx + 1, sp)
        ws = K.attn_workspace(Bc, HKV, G, M, spt)
        outs = []
        for _ in range(2):
            out = torch.empty(Bc * M, HKV * G * D, device="cuda", dtype=torch.float32)
            call(mod, c, cs, 0, ctx, ws, spt, chunk, out)
            outs.append(out.clone())
        torch.cuda.synchronize()
        for nm_, emu in (("emu", True), ("exact", False)):
            e, me = relerr(outs[0], pref(c, cs, ctx, emu))
            e = e if math.isfinite(e) else float("inf")
            d[f"rel_{nm_}"], d[f"mrel_{nm_}"] = max(d[f"rel_{nm_}"], e), max(d[f"mrel_{nm_}"], me)
        det = det and bool(torch.equal(outs[0], outs[1]))
        if c.get("CB8", 0):
            d["cb8_table_err"] = cs.fp8()[5]
    CHK[key(c)] = d
    return d["rel_emu"], det


def time_cfg(mod, c, cs, n, reps, splits=SPLITS):
    out = torch.empty(cs.Bc, HKV * G * D, dtype=torch.bfloat16, device="cuda")
    per = {}
    for sp in splits:
        spt, chunk = plan(c, n, sp)
        if str(spt) in per:
            continue
        ws = K.attn_workspace(cs.Bc, HKV, G, M, spt)

        def fn():
            for r in range(cs.R):
                call(mod, c, cs, r, n - 1, ws, spt, chunk, out)
        per[str(spt)] = gtime(fn, reps) / cs.R * 1e3
    b = min(per, key=per.get)
    return dict(us=per[b], splits=int(b), per_split=per)


gtime = L2.gtime


L2BYTES = 60 * 2 ** 20  # L2 size assumed by r_copies (--l2_mb; 60 MiB = the H200 path, unchanged by default)


def set_hkv(h):
    """per-GPU KV heads (--hkv; default 8 = Llama-3.1-8B TP1). Sets the shape globals of this module and of l2.py (tables,
    codes, dequant), so Case / ref / check / time_cfg run at Hkv h (e.g. 2 = TP4 per GPU); G, M, D are unchanged."""
    global HKV
    HKV = L2.HKV = int(h)


def r_copies(c, Bc, n, l2=None):
    l2 = L2BYTES if l2 is None else l2
    per = Bc * HKV * n * (2 * c["S"] * (128 // c["D"]) + (4 if c["E0"] else 0))  # K + V codes (+ fp16 block means)
    return max(2, math.ceil(3 * l2 / per))


def geo(xs):
    return math.exp(sum(math.log(x) for x in xs) / len(xs))


# ------------------------------------------------------------------------------------------------ stages
def l2_best(nm):
    f, name = L2SRC[nm]
    rows = [r for r in json.load(open(RAW / f))["rows"] if r.get("name") == name and r.get("us") and r["n"] == 131072]
    b = min(rows, key=lambda r: r["us"])["cfg"]
    c = dict(D=b["D"], LK=b["LK"], S=b["S"], NW=b["NW"], STG=b["STG"], SUB=b["SUB"], RK=b["RK"], RV=b["RV"], MB=b["MB"])
    c.update({e: 0 for e in E1}, PS=0, FC=0, SC=1, E0=1)
    return c


def with_e(c, es):
    c = dict(c, **{e: 1 for e in es if e != "E0B"})
    if "E0B" in es:
        c["E0"] = 2
    if "JS" in es:
        c["SUB"] = 2
    return norm(c)


class Runner:
    def __init__(self, a, rec):
        self.a, self.rec = a, rec
        self.done = {(r["key"], r["n"], r["B"]) for r in rec["rows"]}
        self.checked = {}

    def run(self, cfgs, names, tag, wl=WL, reps=None, splits=SPLITS):
        """time every (instance, workload); returns rows of this call (also the cached ones)."""
        reps = reps or self.a.reps
        cfgs = [c for c in {key(c): c for c in cfgs}.values()]
        todo = [c for c in cfgs if any((key(c), n, b) not in self.done for n, b in wl)]
        mod = None
        if todo:
            t0 = time.time()
            mod = build(todo, f"{Path(self.a.out).stem}_{tag}")
            print(f"[L4 {tag}] built {len(todo)} instances in {time.time() - t0:.0f} s", flush=True)
        by_tpl = {}
        for c in todo:
            by_tpl.setdefault(names[key(c)], []).append(c)
        for nm, cs_ in by_tpl.items():
            for n, b in wl:
                cs = None
                for c in cs_:
                    k = key(c)
                    if (k, n, b) in self.done:
                        continue
                    row = dict(key=k, name=nm, cfg=c, n=n, B=b, tag=tag, smem=smem(c))
                    t1 = time.time()
                    try:
                        regs, sm, e, loc = mod.attr(k)
                        row.update(regs=regs, local_bytes=loc)
                        if c.get("AB", 0):  # ablation: wrong outputs by design -> timing only, never a valid "us"
                            if cs is None:
                                torch.cuda.empty_cache()
                                cs = Case(c, b, -(-n // 256) * 256, r_copies(c, b, n))
                            t_ = time_cfg(mod, c, cs, n, reps, splits)
                            row.update(ablation=c["AB"], valid=False, us_ab=t_["us"], splits_ab=t_["splits"],
                                       per_split_ab=t_["per_split"])
                        else:
                            if k not in self.checked:
                                self.checked[k] = check(mod, c)
                            err, det = self.checked[k]
                            row.update(rel=err, det=det)
                            if k in CHK:
                                row.update(px=CHK[k])
                            if err <= (self.a.tol_px if is_px(c) else self.a.tol) and det:
                                if cs is None:
                                    torch.cuda.empty_cache()
                                    cs = Case(c, b, -(-n // 256) * 256, r_copies(c, b, n))
                                row.update(time_cfg(mod, c, cs, n, reps, splits))
                            else:
                                row["fail"] = f"accuracy rel {err:.2e} det {det}"
                    except Exception as ex:
                        row["fail"] = "error: " + traceback.format_exception_only(ex)[-1][:300]
                    row["sec"] = round(time.time() - t1, 1)
                    self.rec["rows"].append(row)
                    self.done.add((k, n, b))
                    json.dump(self.rec, open(self.a.out, "w"), indent=1)
                    print(json.dumps({x: row.get(x) for x in ("name", "tag", "n", "B", "us", "splits", "rel", "regs",
                                                              "fail", "us_ab")}), flush=True)
                del cs
        keys = {key(c) for c in cfgs}
        return [r for r in self.rec["rows"] if r["key"] in keys and (r["n"], r["B"]) in wl]


def score(rows, k):
    us = [r["us"] for r in rows if r["key"] == k and r.get("us")]
    return geo(us) if len(us) == len(WL) else float("inf")


def neighbours(c):
    out = []
    nws = [4, 8, 16]
    i = nws.index(c["NW"])
    for j in (i - 1, i + 1):
        if 0 <= j < 3:
            out.append(dict(c, NW=nws[j]))
    if not c["LD"]:
        out.append(dict(c, STG=6 - c["STG"]))  # 2 <-> 4
    out.append(dict(c, SUB=3 - c["SUB"], JS=c["JS"] if c["SUB"] == 1 else 0))
    for r in (c["RK"] * 2, c["RK"] // 2):
        if 1 <= r <= rcap(c):
            out.append(dict(c, RK=r, RV=r))
    out.append(dict(c, MB=128 if c["MB"] == 255 else 255))
    return [norm(x) for x in out if ok(norm(x))]


REAL = dict(dir=SP.get("l4_real"), B=8, T=131072)  # --real_dir / --real_B / --real_T (axcheck on shark)


def real_full(nm, layer, Bmax=None, Tmax=None):
    """the template's real codebook on the dumped K / V (layer), all Bmax sequences, Tmax tokens (prompts are 125k-129k
    tokens: positions past that repeat the sequence from its start): per side the code planes [S][Bmax, 8, Tmax, NSV]
    uint8, block means / sd [Bmax, 8, Tmax / 128, 128] fp16, the fp16 table bytes [8, S K d], sd and mu / sd [8, 128]."""
    Bmax, Tmax = Bmax or REAL["B"], Tmax or REAL["T"]
    ck = (nm, layer)
    if ck in RFC:
        return RFC[ck]
    RFC.clear()
    st = torch.load(f"{SP.get('cb_dir')}/cb_{REAL_CB[nm]}.pt", weights_only=False)
    assert st["layout"] == "hf" and st.get("post_rope", True), (st["layout"], st.get("post_rope"))
    kv = torch.load(f"{REAL['dir']}/kv_L{layer}.pt")
    d, T = st["d"], Tmax
    res = {}
    for side, X in ((0, kv["K"]), (1, kv["V"])):
        # [B, 8, T, 128] post-RoPE K / V; each prompt (125k-129k tokens) wrapped to T by repeating from its start
        x = torch.stack([xi.float().cuda().repeat(1, -(-T // xi.shape[1]), 1)[:, :T] for xi in X[:Bmax]])
        mu, sd = st["mu"][layer][side].cuda().float(), st["sd"][layer][side].cuda().float()  # [8, 128]
        nb = T // 128
        mb = x.view(Bmax, HKV, nb, 128, D).mean(3)  # block means (BlockMuQuant, N 128, no sinks)
        xs = ((x - mb.repeat_interleave(128, 2)) / sd[None, :, None, :]).permute(1, 0, 2, 3).reshape(HKV, -1, d)
        del x
        cbs = [cb.cuda().float() for cb in st["cb"][layer][side]]  # [8, K, d] per stage
        codes = encode_stages(xs, cbs)
        del xs
        res[side] = dict(planes=[cd.view(HKV, Bmax, T, 128 // d).permute(1, 0, 2, 3).to(torch.uint8).contiguous()
                                 for cd in codes],
                         mb=(mb / sd[None, :, None, :]).half().contiguous(),
                         tab=torch.cat(cbs, 1).half().view(torch.uint8).reshape(HKV, -1).contiguous(),
                         sd=sd.contiguous(), mud=(mu / sd).contiguous())
        torch.cuda.empty_cache()
    RFC[ck] = res
    return res


def real_case(nm, c, layer, Bc, n, R):
    """slice of real_full for Bc sequences, T = n rounded up to 256 tokens, in the kernel's plane layout."""
    full = real_full(nm, layer)
    T = -(-n // 256) * 256
    out = {}
    for side, kk in ((0, "kp"), (1, "vp")):
        f = full[side]
        out[kk] = [torch.cat([p[:Bc, :, :T].reshape(-1) for p in f["planes"]]).contiguous()]
    out["kt"], out["vt"] = full[0]["tab"], full[1]["tab"]
    out["fs"] = [full[0]["sd"], full[0]["mud"], full[1]["sd"], full[1]["mud"]]
    out["mb"] = [[full[s]["mb"][:Bc, :, :T // 128].reshape(Bc * HKV, T // 128, D).contiguous() for s in (0, 1)]]
    return out


RFC = {}


def real_ref(nm, c, layer, cs, Bc, ctx):
    """fp32 reference attention over the dequantised real codes of real_full (same scales / block means as the kernel)"""
    full = real_full(nm, layer)
    T, d = cs.T, c["D"]
    hh = torch.arange(HKV, device="cuda")[None, :, None, None]
    kv = []
    for side in (0, 1):
        f = full[side]
        tab = f["tab"].view(torch.float16).view(HKV, -1, d).float()  # [8, S K, d]
        x = 0
        for s_, pl in enumerate(f["planes"]):
            x = x + tab[hh, pl[:Bc, :, :T].long() + s_ * (1 << c["LK"])]  # [Bc, 8, T, NSV, d]
        x = x.reshape(Bc, HKV, T, D)
        sd = f["sd"][None, :, None, :]
        if c["E0"]:
            x = (x + f["mb"][:Bc, :, :T // 128].float().repeat_interleave(128, 2)) * sd
        else:
            x = (x + f["mud"][None, :, None, :]) * sd
        kv.append(x)
    return K.ref_attention(cs.qkv, kv[0], kv[1], ctx, M, HKV, G, cs.inv).float()


def run_out(mod, c, cs, ctx, sp):
    """fp32 output of one call (splits sp) of instance c on case cs"""
    spt, chunk = plan(c, ctx + 1, sp)
    ws = K.attn_workspace(cs.Bc, HKV, G, M, spt)
    out = torch.empty(cs.Bc * M, HKV * G * D, device="cuda", dtype=torch.float32)
    call(mod, c, cs, 0, ctx, ws, spt, chunk, out)
    torch.cuda.synchronize()
    return out


def twin(c):
    """the same schedule on the old gather / occupancy path (AG 0, KL 0, OC 0; MB as capped)"""
    return norm(dict(c, AG=0, KL=0, OC=0))


def ax_variants(c0):
    """the new axes around one Level 4 centre schedule (only legal ones are kept by the caller)"""
    c0 = dict(c0, **{f: 0 for f in NEWF})
    rc = rcap(c0)  # R x EB = 128 (AG2 needs it)
    out = []
    ags = [dict(AG=1), dict(AG=2), dict(AG=2, KL=1)]
    for g in ags:  # AG / KL at the centre
        out.append(dict(c0, **g))
    nws = [4, 8, 16]
    i = nws.index(c0["NW"])
    nb = [dict(c0, NW=nws[j]) for j in (i - 1, i + 1) if 0 <= j < 3]
    if not c0["LD"]:
        nb.append(dict(c0, STG=6 - c0["STG"]))
    nb.append(dict(c0, SUB=3 - c0["SUB"], JS=c0["JS"] if c0["SUB"] == 1 else 0))
    for y in nb:  # the best AG settings one schedule step away
        for g in (dict(AG=1), dict(AG=2, KL=1)):
            out.append(dict(y, **g))
    for nw, oc in ((4, 4), (8, 2), (8, 3), (8, 4), (16, 2)):  # OC: resident blocks per SM, register cap fitted
        for g in (dict(), dict(AG=1), dict(AG=2, KL=1)):
            base = dict(c0, NW=nw, OC=oc, MB=255, **g)
            fixes = [dict(), dict(SUB=1, JS=0), dict(LD=1)]
            if not g.get("AG", 0) == 2:
                fixes += [dict(RK=c0["RK"] // 2, RV=c0["RV"] // 2), dict(RK=c0["RK"] // 2, RV=c0["RV"] // 2, SUB=1, JS=0),
                          dict(RK=c0["RK"] // 4, RV=c0["RV"] // 4)]
            for fx in fixes:
                x = norm(dict(base, **fx))
                if x["RK"] >= 1 and ok(x):
                    out.append(x)
                    break
    del rc
    return [norm(x) for x in out]



PXSETS = [dict(CB8=1), dict(CB8=2), dict(ACC16=1), dict(QS=1), dict(ACC16=1, QS=1), dict(CB8=1, ACC16=1, QS=1),
          dict(CB8=2, ACC16=1, QS=1), dict(CB8=1, QS=1)]
PXOC = ((16, 2), (8, 2), (8, 3), (8, 4), (4, 6), (4, 8))  # (NW, OC): resident blocks per SM


def px_fit(c):
    """CB8 with AG2 needs R x EB = 128 per side (R = 32 at d4): set the replicas; drop KL without AG"""
    c = dict(c)
    if c.get("CB8", 0) and c.get("AG", 0) == 2:
        c["RK"] = c["RV"] = 128 // ebytes(c)
    return norm(c)


def px_variants(c0):
    """e11px axes around one centre (an e11ax / Level 4 best): every PXSETS entry at the centre (CB8 also with the
    replicas doubled, same smem as fp16), and the register-saving sets with OC (register cap fitted by norm), the first
    smem fix (none, SUB 1, replicas / 2, LD 1, replicas / 2 + SUB 1, replicas / 4) that is legal, plus SUB 1 always"""
    c0 = dict(c0, CB8=0, ACC16=0, QS=0, AB=0)
    out = []
    for px in PXSETS:
        out.append(px_fit(dict(c0, **px)))
        if px.get("CB8") and not c0.get("AG", 0) == 2 and c0["RK"] * 2 <= rcap(dict(c0, **px)):
            out.append(px_fit(dict(c0, RK=c0["RK"] * 2, RV=c0["RV"] * 2, **px)))
    for nw, oc in PXOC:
        for px in (dict(ACC16=1, QS=1), dict(CB8=1, ACC16=1, QS=1), dict(CB8=2, ACC16=1, QS=1)):
            base = dict(c0, NW=nw, OC=oc, MB=255, **px)
            r2, r4 = max(1, c0["RK"] // 2), max(1, c0["RK"] // 4)
            fixes = [dict(), dict(SUB=1, JS=0), dict(RK=r2, RV=r2), dict(LD=1), dict(RK=r2, RV=r2, SUB=1, JS=0),
                     dict(RK=r4, RV=r4), dict(RK=r4, RV=r4, SUB=1, JS=0), dict(AG=1, RK=r2, RV=r2),
                     dict(AG=1, RK=r4, RV=r4, SUB=1, JS=0)]
            got = 0
            for fx in fixes:
                x = px_fit(dict(base, **fx))
                if x["RK"] >= 1 and ok(x):
                    if got == 0 or (x["SUB"] == 1 and got == 1):
                        out.append(x)
                        got += 1
                    if x["SUB"] == 1 or got == 2:
                        break
    return [x for x in out if ok(x)]


def real_x(layer, Bc, T):
    """the dumped bf16 post-RoPE K / V of real_full (same wrap to T), fp32 [Bc, 8, T, 128] each"""
    kv = torch.load(f"{REAL['dir']}/kv_L{layer}.pt")
    return [torch.stack([xi.float().cuda().repeat(1, -(-T // xi.shape[1]), 1)[:, :T] for xi in X[:Bc]])
            for X in (kv["K"], kv["V"])]


def real_cb(nm, c, layer, Bc, T, tabs=None):
    """codebook parts [Bc, 8, T, 128] (K, V) of real_full's codes with its fp16 tables, or tabs (fp32 [8, S K, d])"""
    full = real_full(nm, layer)
    hh = torch.arange(HKV, device="cuda")[None, :, None, None]
    out = []
    for side in (0, 1):
        f = full[side]
        tab = f["tab"].view(torch.float16).view(HKV, -1, c["D"]).float() if tabs is None else tabs[side].view(HKV, -1, c["D"])
        x = 0
        for s_, pl in enumerate(f["planes"]):
            x = x + tab[hh, pl[:Bc, :, :T].long() + s_ * (1 << c["LK"])]
        out.append(x.reshape(Bc, HKV, T, D))
    return out


def encode_stages(r, cbs, chunk=1 << 16):
    """as experiments/25_kvtau/kvtau_common.encode_stages: r [H, N, d] -> greedy residual codes per stage [H, N]"""
    r = r.clone()
    codes = []
    for cb in cbs:
        cn = (cb * cb).sum(-1)
        cs = torch.empty(r.shape[:2], dtype=torch.long, device=r.device)
        for i in range(0, r.shape[1], chunk):
            rr = r[:, i:i + chunk]
            c = (cn[:, None, :] - 2 * torch.bmm(rr, cb.transpose(1, 2))).argmin(-1)
            cs[:, i:i + chunk] = c
            r[:, i:i + chunk] = rr - torch.gather(cb, 1, c[..., None].expand(-1, -1, cb.shape[-1]))
        codes.append(cs)
    return codes


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True,
                    choices=["sel", "cross", "confirm", "real", "nw16", "ax", "axconfirm", "axab", "axcheck", "px",
                             "pxconfirm", "pxcheck"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--prev", nargs="*", default=[])
    ap.add_argument("--reps", type=int, default=7)
    ap.add_argument("--tol", type=float, default=5e-3)
    ap.add_argument("--tol_px", type=float, default=5e-3, help="e11px: max rel error vs the emulated reference")
    ap.add_argument("--tpl", nargs="*", default=list(TPL))
    ap.add_argument("--wl", default=None, help="smoke: n:B,n:B")
    ap.add_argument("--arch", default="9.0", choices=sorted(LIM))
    ap.add_argument("--dry", action="store_true", help="ax: list the instances only")
    ap.add_argument("--centres", nargs="*", default=[], help="ax: substrings selecting centre keys (smoke)")
    ap.add_argument("--ab_wl", default="131072:4", help="axab workload n:B")
    ap.add_argument("--cfgs", nargs="*", default=[], help="axcheck: json configs (instead of --prev)")
    ap.add_argument("--real_dir", default=REAL["dir"])
    ap.add_argument("--real_B", type=int, default=REAL["B"])
    ap.add_argument("--real_T", type=int, default=REAL["T"])
    ap.add_argument("--real_layers", default="0,15,31", help="axcheck: real-code layers ('' = none)")
    ap.add_argument("--hkv", type=int, default=8, help="KV heads per GPU (8 = TP1; 2 = TP4 per-GPU shape)")
    ap.add_argument("--l2_mb", type=float, default=60, help="L2 size (MiB) for the cache copies (> 3 x L2)")
    ap.add_argument("--splits", default=None, help="split counts timed per instance, e.g. 1,2,4,...,128 (default 1-64)")
    a = ap.parse_args()
    ARCH = a.arch
    set_hkv(a.hkv)
    L2BYTES = int(a.l2_mb * 2 ** 20)
    if a.splits:
        SPLITS[:] = [int(x) for x in a.splits.split(",")]
    if HKV != 8:  # the real-code paths (l4_dump_kv.py dumps, cb_*.pt) are Hkv 8
        assert a.stage != "real", "--stage real needs --hkv 8"
        a.real_layers = ""
    REAL.update(dir=a.real_dir, B=a.real_B, T=a.real_T)
    if a.stage in ("ax", "axconfirm", "axab", "axcheck") and a.tpl == list(TPL):
        a.tpl = ["d4 K256", "d4 K128", "d4 K64"]
    if a.stage in ("px", "pxconfirm", "pxcheck") and a.tpl == list(TPL):
        a.tpl = ["d4 K256"]
    if a.wl:
        WL[:] = [tuple(int(x) for x in w.split(":")) for w in a.wl.split(",")]
    rec = dict(stage=a.stage, started=time.strftime("%F %T"), rows=[], log=[])
    if Path(a.out).exists():
        rec = json.load(open(a.out))
    R = Runner(a, rec)
    prev = [r for p in a.prev for r in json.load(open(p))["rows"]]
    if a.stage == "sel":
        for nm in a.tpl:
            base = l2_best(nm)
            names = {}
            cur, left = [], list(SELX)
            best_s, rnd = None, 0
            while left:
                cand = {(): base} if rnd == 0 else {}
                for e in left:
                    cand[tuple(cur + [e])] = with_e(base, cur + [e])
                if rnd == 0:
                    cand[tuple(SELX)] = with_e(base, SELX)
                cand = {k: v for k, v in cand.items() if ok(v)}
                for v in cand.values():
                    names[key(v)] = nm
                rows = R.run(list(cand.values()), names, f"sel_{nm.split()[0]}{nm.split()[1]}_r{rnd}")
                sc = {k: score(rows, key(v)) for k, v in cand.items()}
                if rnd == 0:
                    best_s = sc[()]
                    rec["log"].append(dict(name=nm, round=0, base=key(base), scores={"+".join(k) or "base": s
                                                                                    for k, s in sc.items()}))
                    sc.pop(tuple(SELX), None)
                    sc.pop((), None)
                kbest = min(sc, key=sc.get)
                rec["log"].append(dict(name=nm, round=rnd, scores={"+".join(k): s for k, s in sc.items()},
                                       pick="+".join(kbest), gain=best_s / sc[kbest] - 1))
                json.dump(rec, open(a.out, "w"), indent=1)
                if sc[kbest] < best_s * (1 - 0.005):
                    best_s, cur = sc[kbest], list(kbest)
                    left = [e for e in SELX if e not in cur]
                    rnd += 1
                else:
                    break
            rec["log"].append(dict(name=nm, selected=cur, cfg=with_e(base, cur), score=best_s))
            json.dump(rec, open(a.out, "w"), indent=1)
            print(f"[L4 sel] {nm}: selected {cur} geo {best_s:.1f} us", flush=True)
    elif a.stage == "cross":
        srec = json.load(open(a.prev[0]))
        sel = {x["name"]: x for x in srec["log"] if "selected" in x}
        cfgs, names = [], {}
        for nm in a.tpl:
            # centre: the greedy pick, or all elements on when that scored better in round 0 (greedy cannot reach it
            # when single elements hurt alone but help together, e.g. IL / LD with E0b)
            c0 = sel[nm]["cfg"]
            allon = with_e(l2_best(nm), SELX)
            s_all = score([r for r in srec["rows"] if r["name"] == nm], key(allon))
            if s_all < sel[nm]["score"]:
                c0 = allon
            rec["log"].append(dict(name=nm, centre=key(c0), greedy=sel[nm]["score"], all_on=s_all))
            for ps, fc in itertools.product((0, 1), (0, 1)):
                cc = dict(c0, PS=ps, FC=fc)
                for x in [cc] + neighbours(cc):
                    if ok(x):
                        cfgs.append(x)
                        names[key(x)] = nm
        R.run(cfgs, names, "cross")
    elif a.stage == "nw16":
        # follow-up of README anomaly 3: NW 16 with register cap 128 (two steps from the cross centres), around two
        # centres per template: all-on (E0b) and the large-B best (the confirm best at 128k B8), each centre alone,
        # with each element toggled, and with the other STG; E0b everywhere (--prev: l4_confirm1.json)
        cfgs, names = [], {}
        bpw = json.load(open(a.prev[0]))["best_per_wl"]
        crow = {r["key"]: r["cfg"] for r in json.load(open(a.prev[0]))["rows"]}
        for nm in a.tpl:
            cents = [with_e(l2_best(nm), SELX), dict(crow[bpw[f"{nm}|131072|8"]], E0=2)]
            for c0 in cents:
                c0 = norm(dict(c0, NW=16, MB=128, E0=2, PS=0, FC=0))
                var = [c0, norm(dict(c0, STG=6 - c0["STG"], LD=0))]
                for e in E1:
                    x = dict(c0, **{e: 1 - c0[e]})
                    if e == "JS" and x["JS"]:
                        x["SUB"] = 2
                    var.append(norm(x))
                for x in var:
                    if ok(x):
                        cfgs.append(x)
                        names[key(x)] = nm
        R.run(cfgs, names, "nw16")
    elif a.stage == "ax":
        cfgs, names = [], {}
        bpw, crow = {}, {}
        for p in a.prev:  # later files override (l4b over l4 for K128 / K64)
            d_ = json.load(open(p))
            bpw.update(d_.get("best_per_wl", {}))
            crow.update({r["key"]: r["cfg"] for r in d_["rows"]})
        for nm in a.tpl:
            cents = sorted({bpw[f"{nm}|{n}|{b}"] for n, b in WL if f"{nm}|{n}|{b}" in bpw})
            if a.centres:
                cents = [k for k in cents if any(x in k for x in a.centres)] or cents
            rec["log"].append(dict(name=nm, centres=cents))
            for k0 in cents:
                c0 = dict(crow[k0])
                if not ok(c0):  # other arch: the centre itself is not legal (e.g. 4090 smem); fit it first
                    for fx in (dict(NW=8), dict(NW=8, STG=2), dict(NW=4), dict(NW=4, STG=2)):
                        if ok(norm(dict(c0, **fx))):
                            c0 = norm(dict(c0, **fx))
                            break
                    else:
                        continue
                for x in [c0] + ax_variants(c0):
                    if ok(x):
                        cfgs.append(x)
                        names[key(x)] = nm
        print(f"[L4 ax] {len({key(c) for c in cfgs})} instances", flush=True)
        if not a.dry:
            R.run(cfgs, names, "ax")
    elif a.stage == "axconfirm":
        cfgs, names, per_wl = [], {}, {}
        axr = [r for r in json.load(open(a.prev[0]))["rows"] if r.get("us")]
        bpw, crow = {}, {}
        for p in a.prev[1:]:
            d_ = json.load(open(p))
            bpw.update(d_.get("best_per_wl", {}))
            crow.update({r["key"]: r["cfg"] for r in d_["rows"]})
        base_wl = {}
        for nm in a.tpl:
            for n, b in WL:
                x = [r for r in axr if r["name"] == nm and r["n"] == n and r["B"] == b]
                if x:
                    bb = min(x, key=lambda r: r["us"])
                    per_wl[f"{nm}|{n}|{b}"] = bb["key"]
                    cfgs.append(bb["cfg"])
                    names[bb["key"]] = nm
                    x0 = [r for r in x if not any(r["cfg"].get(f, 0) for f in NEWF)]  # best on the old axes, same search
                    if x0:
                        b0 = min(x0, key=lambda r: r["us"])
                        base_wl[f"{nm}|{n}|{b}"] = b0["key"]
                        cfgs.append(b0["cfg"])
                        names[b0["key"]] = nm
                ko = bpw.get(f"{nm}|{n}|{b}")
                if ko and ok(crow[ko]):
                    cfgs.append(crow[ko])
                    names[ko] = nm
        rec["best_per_wl_ax"] = per_wl
        rec["best_per_wl_base"] = base_wl
        rec["best_per_wl_old"] = {k: v for k, v in bpw.items() if k.split("|")[0] in a.tpl and ok(crow[v])}
        R.run(cfgs, names, "axconfirm", reps=11)
    elif a.stage == "axab":
        cfgs, names = [], {}
        n_ab, b_ab = (int(x) for x in a.ab_wl.split(":"))
        cr = [r for r in json.load(open(a.prev[0]))["rows"] if r.get("us") and r["n"] == n_ab and r["B"] == b_ab]
        bpw, crow = {}, {}
        for p in a.prev[1:]:
            d_ = json.load(open(p))
            bpw.update(d_.get("best_per_wl", {}))
            crow.update({r["key"]: r["cfg"] for r in d_["rows"]})
        picks = []
        for nm in a.tpl:
            x = [r for r in cr if r["name"] == nm]
            if x:
                picks.append((nm, "new", min(x, key=lambda r: r["us"])["cfg"]))
            ko = bpw.get(f"{nm}|{n_ab}|{b_ab}")
            x0 = [r for r in x if not any(r["cfg"].get(f, 0) for f in NEWF)]
            if ko and ok(crow[ko]):
                picks.append((nm, "old", crow[ko]))
            elif x0:  # the old best is not legal here (other arch): the best old-axes row of the confirm
                picks.append((nm, "old", min(x0, key=lambda r: r["us"])["cfg"]))
        rec["picks"] = [dict(name=nm, which=w, key=key(c)) for nm, w, c in picks]
        for nm, w, c in picks:
            for ab in range(5):
                x = dict(c, AB=ab)
                cfgs.append(x)
                names[key(x)] = nm
        R.run(cfgs, names, "axab", wl=[(n_ab, b_ab)], reps=11)
    elif a.stage == "axcheck":
        if a.cfgs:
            items = [(nm, json.loads(x)) for x in a.cfgs for nm in [a.tpl[0]]]
        else:
            items = [(r["name"], r["cfg"]) for r in json.load(open(a.prev[0]))["rows"] if r["name"] in a.tpl]
        items = list({key(c): (nm, c) for nm, c in items}.values())
        allc = {key(c): c for _, c in items}
        for _, c in items:
            allc.setdefault(key(twin(c)), twin(c))
        mod = build(list(allc.values()), f"{Path(a.out).stem}_axcheck")
        layers = [int(x) for x in a.real_layers.split(",")] if a.real_layers else []
        for nm, c in items:
            k, kt = key(c), key(twin(c))
            row = dict(key=k, name=nm, cfg=c, twin=kt, smem=smem(c))
            try:
                regs, _, _, loc = mod.attr(k)
                row.update(regs=regs, local_bytes=loc)
                row["rel"], row["det"] = check(mod, c)  # dummy codes (the Level 4 check)
                same = []
                for Bc, ctx, sp in CASES:  # bit-identity with the twin on the dummy cases
                    T = -(-(ctx + 1 + 8) // 256) * 256
                    cs = Case(c, Bc, T, 1, seed=ctx)
                    sp = sp or max(1, -(-(ctx + 1) // 256))
                    same.append(bool(torch.equal(run_out(mod, c, cs, ctx, sp), run_out(mod, twin(c), cs, ctx, sp))))
                row["twin_equal_dummy"] = all(same)
                if nm in REAL_CB and layers and Path(f"{REAL['dir']}/kv_L{layers[0]}.pt").exists() and \
                        Path(f"{SP.get('cb_dir')}/cb_{REAL_CB[nm]}.pt").exists():
                    rr = []
                    for layer in layers:
                        for Bc, ctx, sp in ((1, 5000, 4), (2, REAL["T"] - 300, 8), (1, 37, 1)):
                            cs = Case(c, Bc, -(-(ctx + 1) // 256) * 256, 1, real=real_case(nm, c, layer, Bc, ctx + 1, 1))
                            ref = real_ref(nm, c, layer, cs, Bc, ctx)
                            o1, o2 = run_out(mod, c, cs, ctx, sp), run_out(mod, c, cs, ctx, sp)
                            ot = run_out(mod, twin(c), cs, ctx, sp)
                            err = (o1 - ref).abs().max().item() / ref.abs().max().item()
                            rr.append(dict(layer=layer, Bc=Bc, ctx=ctx, splits=sp, rel=err, det=bool(torch.equal(o1, o2)),
                                           twin_equal=bool(torch.equal(o1, ot))))
                    row["real"] = rr
                    row["real_rel_max"] = max(x["rel"] for x in rr)
                    row["real_ok"] = all(x["rel"] <= a.tol and x["det"] for x in rr)
                    row["twin_equal_real"] = all(x["twin_equal"] for x in rr)
                row["pass"] = row["rel"] <= a.tol and row["det"] and row.get("real_ok", True)
            except Exception as ex:
                row["fail"] = "error: " + traceback.format_exception_only(ex)[-1][:300]
                row["pass"] = False
            rec["rows"].append(row)
            json.dump(rec, open(a.out, "w"), indent=1)
            print(json.dumps({x: row.get(x) for x in ("name", "key", "regs", "local_bytes", "rel", "det", "twin_equal_dummy",
                                                      "real_rel_max", "twin_equal_real", "pass", "fail")}), flush=True)
    elif a.stage == "px":
        cfgs, names = [], {}
        bpw, crow = {}, {}
        for p in a.prev:  # later files override; an axconfirm json's best_per_wl_ax overrides best_per_wl
            d_ = json.load(open(p))
            bpw.update(d_.get("best_per_wl", {}))
            bpw.update(d_.get("best_per_wl_ax", {}))
            crow.update({r["key"]: r["cfg"] for r in d_["rows"]})
        for nm in a.tpl:
            cents = sorted({bpw[f"{nm}|{n}|{b}"] for n, b in WL if f"{nm}|{n}|{b}" in bpw})
            if a.centres:
                cents = [k for k in cents if any(x in k for x in a.centres)] or cents
            rec["log"].append(dict(name=nm, centres=cents))
            for k0 in cents:
                c0 = dict(crow[k0])
                if not ok(c0):
                    for fx in (dict(NW=8), dict(NW=8, STG=2), dict(NW=4), dict(NW=4, STG=2)):
                        if ok(norm(dict(c0, **fx))):
                            c0 = norm(dict(c0, **fx))
                            break
                    else:
                        continue
                for x in [c0] + px_variants(c0):
                    if ok(x):
                        cfgs.append(x)
                        names[key(x)] = nm
        print(f"[L4 px] {len({key(c) for c in cfgs})} instances", flush=True)
        if a.dry:
            json.dump(list({key(c): c for c in cfgs}.values()), open(a.out + ".dry.json", "w"), indent=0)
        else:
            R.run(cfgs, names, "px")
    elif a.stage == "pxconfirm":
        cfgs, names, per_wl, ex_wl = [], {}, {}, {}
        pxr = [r for r in json.load(open(a.prev[0]))["rows"] if r.get("us")]
        bpw, crow = {}, {}
        for p in a.prev[1:]:
            d_ = json.load(open(p))
            bpw.update(d_.get("best_per_wl", {}))
            bpw.update(d_.get("best_per_wl_ax", {}))
            crow.update({r["key"]: r["cfg"] for r in d_["rows"]})
        for nm in a.tpl:
            for n, b in WL:
                x = [r for r in pxr if r["name"] == nm and r["n"] == n and r["B"] == b]
                if not x:
                    continue
                bb = min(x, key=lambda r: r["us"])
                per_wl[f"{nm}|{n}|{b}"] = bb["key"]
                cfgs.append(bb["cfg"])
                names[bb["key"]] = nm
                x0 = [r for r in x if not is_px(r["cfg"])]  # best exact row (QS allowed) of the same search
                if x0:
                    b0 = min(x0, key=lambda r: r["us"])
                    ex_wl[f"{nm}|{n}|{b}"] = b0["key"]
                    cfgs.append(b0["cfg"])
                    names[b0["key"]] = nm
                ko = bpw.get(f"{nm}|{n}|{b}")
                if ko and ok(crow[ko]):
                    cfgs.append(crow[ko])
                    names[ko] = nm
        rec["best_per_wl_px"] = per_wl
        rec["best_per_wl_exact"] = ex_wl
        rec["best_per_wl_prev"] = {k: v for k, v in bpw.items() if k.split("|")[0] in a.tpl and ok(crow[v])}
        R.run(cfgs, names, "pxconfirm", reps=11)
    elif a.stage == "pxcheck":
        if a.cfgs:
            items = [(a.tpl[0], norm(json.loads(x))) for x in a.cfgs]
        else:
            items = [(r["name"], r["cfg"]) for r in json.load(open(a.prev[0]))["rows"] if r["name"] in a.tpl]
        items = list({key(c): (nm, c) for nm, c in items}.values())
        allc = {key(c): c for _, c in items}
        qtw = lambda c: norm(dict(c, QS=0))  # noqa: E731  (QS is exact: bit-identical twin)
        for _, c in items:
            if c.get("QS", 0):
                allc.setdefault(key(qtw(c)), qtw(c))
        mod = build(list(allc.values()), f"{Path(a.out).stem}_pxcheck")
        layers = [int(x) for x in a.real_layers.split(",")] if a.real_layers else []
        for nm, c in items:
            k = key(c)
            row = dict(key=k, name=nm, cfg=c, smem=smem(c))
            try:
                regs, _, _, loc = mod.attr(k)
                row.update(regs=regs, local_bytes=loc)
                if not ok(c):  # e.g. smem over this arch's per-block limit: the launch would fail
                    raise ValueError(f"not legal on sm_{ARCH} (smem {smem(c)} B)")
                row["rel"], row["det"] = check(mod, c)
                row["px"] = CHK.get(k)
                if c.get("QS", 0):
                    same = []
                    for Bc, ctx, sp in CASES:
                        T = -(-(ctx + 1 + 8) // 256) * 256
                        cs = Case(c, Bc, T, 1, seed=ctx)
                        sp = sp or max(1, -(-(ctx + 1) // 256))
                        same.append(bool(torch.equal(run_out(mod, c, cs, ctx, sp), run_out(mod, qtw(c), cs, ctx, sp))))
                    row["qs_twin_equal_dummy"] = all(same)
                if nm in REAL_CB and layers and Path(f"{REAL['dir']}/kv_L{layers[0]}.pt").exists():
                    rr = []
                    for layer in layers:
                        for Bc, ctx, sp in ((1, 5000, 4), (2, REAL["T"] - 300, 8)):
                            T = -(-(ctx + 1) // 256) * 256
                            cs = Case(c, Bc, T, 1, real=real_case(nm, c, layer, Bc, ctx + 1, 1))
                            kcb, vcb = real_cb(nm, c, layer, Bc, T)
                            ref_x = pref(c, cs, ctx, False, kcb, vcb)  # exact: fp16 tables, fp32 q
                            if c.get("CB8", 0):
                                kcb, vcb = real_cb(nm, c, layer, Bc, T, tabs=cs.fp8()[3:5])
                            ref_e = pref(c, cs, ctx, True, kcb, vcb)  # the kernel's precision
                            o1, o2 = run_out(mod, c, cs, ctx, sp), run_out(mod, c, cs, ctx, sp)
                            Kx, Vx = real_x(layer, Bc, T)  # the VQ error itself (bf16 K / V vs the fp16-table VQ)
                            ref_kv = K.ref_attention(cs.qkv, Kx, Vx, ctx, M, HKV, G, cs.inv).float()
                            del Kx, Vx
                            e_x, me_x = relerr(o1, ref_x)
                            e_e, me_e = relerr(o1, ref_e)
                            e_vq, me_vq = relerr(ref_x, ref_kv)
                            r_ = dict(layer=layer, Bc=Bc, ctx=ctx, splits=sp, rel_exact=e_x, mrel_exact=me_x, rel_emu=e_e,
                                      mrel_emu=me_e, vq_rel=e_vq, vq_mrel=me_vq, ratio_mean=me_x / me_vq,
                                      det=bool(torch.equal(o1, o2)))
                            if c.get("QS", 0):
                                r_["qs_twin_equal"] = bool(torch.equal(o1, run_out(mod, qtw(c), cs, ctx, sp)))
                            if c.get("CB8", 0):
                                r_["cb8_table_err"] = cs.fp8()[5]
                            rr.append(r_)
                            del cs
                            torch.cuda.empty_cache()
                    row["real"] = rr
                    row["real_rel_emu_max"] = max(x["rel_emu"] for x in rr)
                    row["real_mrel_exact_max"] = max(x["mrel_exact"] for x in rr)
                    row["real_ratio_mean_max"] = max(x["ratio_mean"] for x in rr)
                    row["real_ok"] = all(x["rel_emu"] <= a.tol_px and x["det"] for x in rr)
                row["pass"] = row["rel"] <= a.tol_px and row["det"] and row.get("real_ok", True) and \
                    row.get("qs_twin_equal_dummy", True) and all(x.get("qs_twin_equal", True) for x in row.get("real", []))
            except Exception as ex:
                row["fail"] = "error: " + traceback.format_exception_only(ex)[-1][:300]
                row["pass"] = False
            rec["rows"].append(row)
            json.dump(rec, open(a.out, "w"), indent=1)
            print(json.dumps({x: row.get(x) for x in ("name", "key", "regs", "local_bytes", "rel", "det", "real_rel_emu_max",
                                                      "real_mrel_exact_max", "real_ratio_mean_max", "pass", "fail")}),
                  flush=True)
    elif a.stage == "confirm":
        cfgs, names, per_wl = [], {}, {}
        for nm in a.tpl:
            rs = [r for r in prev if r["name"] == nm and r.get("us")]
            for n, b in WL:
                x = [r for r in rs if r["n"] == n and r["B"] == b]
                if x:
                    bb = min(x, key=lambda r: r["us"])
                    per_wl[(nm, n, b)] = bb["key"]
                    cfgs.append(bb["cfg"])
                    names[bb["key"]] = nm
            base = l2_best(nm)
            cfgs.append(base)
            names[key(base)] = nm
            kb = min({r["key"]: score(rs, r["key"]) for r in rs}.items(), key=lambda kv: kv[1])[0]
            cb = next(r["cfg"] for r in rs if r["key"] == kb)
            if nm in ("R2 d8 K256 S2", "P0 d8 K256"):  # same format as tuned 36 (SC, no block mean)
                x = dict(cb, E0=0)
                cfgs.append(x)
                names[key(x)] = nm
            if nm in ("d4 K256", "R2 d8 K256 S2"):  # E0a vs E0b at the template's best
                x = dict(cb, E0=3 - cb["E0"])
                cfgs.append(x)
                names[key(x)] = nm
            if nm == "d4 K256":
                for sc_, e0 in ((0, 0), (1, 0), (1, cb["E0"])):
                    x = dict(cb, SC=sc_, E0=e0)
                    cfgs.append(x)
                    names[key(x)] = nm
        rec["best_per_wl"] = {f"{k[0]}|{k[1]}|{k[2]}": v for k, v in per_wl.items()}
        R.run(cfgs, names, "confirm", reps=11)
    else:
        for nm in a.tpl:
            rs = [r for r in prev if r["name"] == nm and r.get("us")]
            kb = min({r["key"]: score(rs, r["key"]) for r in rs}.items(), key=lambda kv: kv[1])[0]
            c = next(r["cfg"] for r in rs if r["key"] == kb)
            mod = build([c], f"{Path(a.out).stem}_{nm.split()[0]}{nm.split()[1]}")
            for src, (n, b) in itertools.product(["dummy", 0, 15, 31], WL):
                if True:
                    if any(r["key"] == kb and r["n"] == n and r["B"] == b and r["codes"] == str(src) for r in rec["rows"]):
                        continue
                    torch.cuda.empty_cache()
                    Rr = r_copies(c, b, n)
                    T = -(-n // 256) * 256
                    if src == "dummy":
                        cs = Case(c, b, T, Rr)
                    else:
                        cs = Case(c, b, T, 1, real=real_case(nm, c, src, b, n, 1))
                        cs.R = 1
                    # real codes: one copy, the R graph replays reuse it -> time with R copies of the same planes would
                    # hit L2 for small caches; use R distinct tensors (copies) so every replay reads from DRAM
                    if src != "dummy" and Rr > 1:
                        cs.kp = [cs.kp[0].clone() for _ in range(Rr)]
                        cs.vp = [cs.vp[0].clone() for _ in range(Rr)]
                        cs.mb = [[m_.clone() for m_ in cs.mb[0]] for _ in range(Rr)]
                        cs.R = Rr
                    row = dict(key=kb, name=nm, cfg=c, n=n, B=b, codes=str(src))
                    row.update(time_cfg(mod, c, cs, n, 11))
                    rec["rows"].append(row)
                    json.dump(rec, open(a.out, "w"), indent=1)
                    print(json.dumps({x: row.get(x) for x in ("name", "n", "B", "codes", "us", "splits")}), flush=True)
                    del cs
    rec["done"] = True
    rec["finished"] = time.strftime("%F %T")
    json.dump(rec, open(a.out, "w"), indent=1)
    print(f"[L4 {a.stage}] done {time.strftime('%T')}", flush=True)
