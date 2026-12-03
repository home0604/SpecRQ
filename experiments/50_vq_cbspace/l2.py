"""E10 C1 Level 2 driver: the approved codebook configs in the generalised VQ attention kernel (csrc/vqgen.cuh), dummy
codebooks and codes, K1 accounting (experiments/49_kivi_hopper/gen.py): B4 x Hkv8, M1, G4, partial kernel + split
combine, CUDA graph over R cache copies (> 3 x L2, reads from DRAM), median of 11, µs per layer.
Accuracy (SEARCH_SPACE.md §7): every instance vs an fp32 reference attention over the dequantised dummy K / V (same
tables, fp8 / int8 decoded exactly, the "1 + f" stage only on its tiles) at ctx 37 / 1000 / 30000 (15k-token chunks),
rel <= 5e-3, two runs bit-identical; only passing instances are timed.
Stages: search (per codebook config: warps x sub-steps x pipeline stages x register cap x replicas (max that fit,
1/2, 1/4), n 128k,
splits 4-32), confirm (best instance per codebook config, 32k / 64k / 128k, fresh process).
Usage (EMPTY GPU, env nestvq_fi): python l2.py --stage search --out l2_search.json"""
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
sys.path.insert(0, str(HERE.parent / "49_kivi_hopper"))
sys.path.insert(0, str(HERE.parent.parent))
import kivi_h as KH  # noqa: E402
import specrq.kvq.kernels as K  # noqa: E402
from specrq import paths as SP  # noqa: E402  (configs/defaults.toml [paths])

FIELDS = ("D", "LK", "S", "F", "P", "NW", "STG", "SUB", "RK", "RV", "MB", "HB", "SH", "SW", "LK2")
DEFAULTS = dict(HB=1, SH=0, SW=0, LK2=0)  # LK2: log2 K of stages >= 1 (0 = LK)  # Level 3 axes (S2a heads per block, S2b shared table, S1c swizzle); Level 2 = these
B, HKV, G, M, D = 4, 8, 4, 1, 128
PN = ["fp16", "fp8", "int8"]
# E11 cross-hardware (opt-in --arch): build arch, per-block opt-in smem cap and L2 size; defaults = the H200 path
ARCH = "9.0"
SMEM_KB = {"9.0": 227, "8.9": 99, "8.6": 99, "8.0": 163}  # cudaDevAttrMaxSharedMemoryPerBlockOptin / 1024
SMEM_CAP = 227 * 1024
L2_BYTES = 60 * 2 ** 20
# approved candidates (supervisor, 11-29): name -> (D, LK, S, F, P)
CANDS = {"P0 d8 K256": (8, 8, 1, 0, 0), "R2 d8 K256 S2": (8, 8, 2, 0, 0), "d4 K256": (4, 8, 1, 0, 0),
         "d4 K64": (4, 6, 1, 0, 0), "d8 K1024 fp8": (8, 10, 1, 0, 1), "P8 d8 K256 S1+f0.25": (8, 8, 2, 1, 0),
         "P3 d8 K4096 fp8": (8, 12, 1, 0, 1), "d8 K1024 S1+f0.25 fp8": (8, 10, 2, 1, 1),
         "spare d4 K64 S1+f0.25": (4, 6, 2, 1, 0)}
# above 2 bits (supervisor 11-29, e44km follow-up): name -> (D, LK, S, F, P, LK2)
CANDS_X = {"P12 d4 K256": (4, 8, 1, 0, 0, 0), "R2 d8 K256 S2": (8, 8, 2, 0, 0, 0), "d4 K512": (4, 9, 1, 0, 0, 0),
           "d4 K1024": (4, 10, 1, 0, 0, 0), "d4 K256 + K16": (4, 8, 2, 0, 0, 4), "R3 d8 K256 S3": (8, 8, 3, 0, 0, 0),
           # tau-measured configs without a cost yet (e44km; fp16 entries as in the tau run)
           "P13 d4 K128": (4, 7, 1, 0, 0, 0), "P1 d8 K1024 fp16": (8, 10, 1, 0, 0, 0),
           "P2 d8 K4096 fp16": (8, 12, 1, 0, 0, 0), "P7 d8 K256 + K16": (8, 8, 2, 0, 0, 4),
           "P11 d8 K256 + K64": (8, 8, 2, 0, 0, 6)}
# E11 P2 batch grid (opt-in --cands b): the templates of the batch-axis cost table
CANDS_B = {"P0 d8 K256": (8, 8, 1, 0, 0, 0), "P6 d4 K64": (4, 6, 1, 0, 0, 0), "P13 d4 K128": (4, 7, 1, 0, 0, 0),
           "P12 d4 K256": (4, 8, 1, 0, 0, 0), "R2 d8 K256 S2": (8, 8, 2, 0, 0, 0), "d4 K512": (4, 9, 1, 0, 0, 0)}


def key(c):
    c = dict(DEFAULTS, **c)
    return "_".join(f"{f}{c[f]}" for f in FIELDS)


def lk1(c):
    c = dict(DEFAULTS, **c)
    return c["LK2"] or c["LK"]


def cbits(lk):  # code bits per stage (4: two codes per byte, 8, 16)
    return 4 if lk <= 4 else (8 if lk <= 8 else 16)


def cbt(c, s):  # plane bytes per token of stage s
    return (128 // c["D"]) * cbits(c["LK"] if s == 0 else lk1(c)) // 8


def tent(c):
    return (1 << c["LK"]) + (c["S"] - 1) * (1 << lk1(c))


def toff(c, s):
    return 0 if s == 0 else (1 << c["LK"]) + (s - 1) * (1 << lk1(c))


def bits(c):
    fr = (1.0, 0.25, 0.5)[c["F"]]
    if c["S"] == 1:
        return c["LK"] / c["D"]
    return (c["LK"] + lk1(c) * (c["S"] - 2 + fr)) / c["D"]


def eb(c):
    return c["D"] * (2 if c["P"] == 0 else 1)


def smem(c):
    c = dict(DEFAULTS, **c)
    nt = 1 if c["SH"] else c["HB"]
    tabs = nt * tent(c) * eb(c) * (c["RK"] + c["RV"])
    ring = c["NW"] * c["STG"] * 2 * 16 * c["SUB"] * sum(cbt(c, s) for s in range(c["S"]))
    merge = c["NW"] * (4 * 128 + 8) * 4
    r0 = (tabs + 15) // 16 * 16
    return r0 + max(ring, merge)


def rcap(e):
    return {4: 32, 8: 16, 16: 8, 32: 8}[e]


def with_replicas(c):
    """largest equal power-of-2 replicas (K and V) that fit, <= the conflict-free cap; None if even R 1 does not fit."""
    r = rcap(eb(c))
    while r >= 1:
        cc = dict(c, RK=r, RV=r)
        if smem(cc) <= SMEM_CAP:
            return cc
        r //= 2
    return None


def build(cfgs, name, per=4, jobs=22):
    from torch.utils.cpp_extension import load
    os.environ.setdefault("CUDA_HOME", "/usr/local/cuda-12.9")
    os.environ.setdefault("CC", "/usr/bin/gcc-11")
    os.environ.setdefault("CXX", "/usr/bin/g++-11")
    os.environ["TORCH_CUDA_ARCH_LIST"] = ARCH
    os.environ["MAX_JOBS"] = str(jobs)
    if ARCH != "9.0":  # E11 xhw: separate build dir / module name per arch (the 9.0 default path is unchanged)
        name = f"{name}_sm{ARCH.replace('.', '')}"
    d = Path(SP.get("l4_gen")) / name
    d.mkdir(parents=True, exist_ok=True)
    srcs = [str(HERE / "csrc" / "vqgen_main.cpp")]
    for i in range(0, len(cfgs), per):
        body = ['#include "vqgen.cuh"', "namespace {"]
        for j, c in enumerate(cfgs[i:i + per]):
            c = dict(DEFAULTS, **c)
            body.append(f"struct C{j} {{ " + " ".join(f"static constexpr int {f} = {c[f]};" for f in FIELDS) + " };")
            body.append(f'static vg::Reg r{j}("{key(c)}", &vg::launch<C{j}>, &vg::attr<C{j}>);')
        body.append("}")
        txt = "\n".join(body) + "\n"
        f = d / f"tu_{hashlib.md5(txt.encode()).hexdigest()[:12]}.cu"
        if not f.exists():
            f.write_text(txt)
        srcs.append(str(f))
    return load(f"c1_l2_{name}", srcs, extra_include_paths=[str(HERE / "csrc")],
                extra_cuda_cflags=["-O3", "-lineinfo", "--use_fast_math", "-ccbin", "/usr/bin/g++-11"],
                build_directory=str(d), verbose=False)


# ------------------------------------------------------------------------------------------------ dummy data
def make_tables(c, gen, dev):
    """[Hkv, TENT, d] (stage 0's K entries, then K1 per later stage) in the stored precision (uint8 bytes) and its
    exact fp32 value."""
    x = torch.randn(HKV, tent(c), c["D"], device=dev, generator=gen) * (0.6 / c["S"] ** 0.5)
    x[:, :1 << c["LK"]] += 0.3 * torch.randn(HKV, 1, c["D"], device=dev, generator=gen)
    if c["P"] == 0:
        t = x.half()
        return t.view(torch.uint8).reshape(HKV, -1).contiguous(), t.float()
    if c["P"] == 1:
        t = (x * 4).to(torch.float8_e4m3fn)
        return t.view(torch.uint8).reshape(HKV, -1).contiguous(), t.float()
    t = (x * 20).round().clamp(-127, 127).to(torch.int8)
    return t.view(torch.uint8).reshape(HKV, -1).contiguous(), t.float()


def make_codes(c, Bc, T, gen, dev):
    """one flat uint8 buffer: stage 0 plane [Bc * Hkv, T, CBT_0], then each later stage [Bc * Hkv, T, CBT_1] (codes packed
    little endian: 4-bit two per byte (even index low nibble), 8-bit, or 16-bit); values: list of int64 [BH, T, NSV]."""
    nsv = 128 // c["D"]
    planes, vals = [], []
    for s in range(c["S"]):
        lk = c["LK"] if s == 0 else lk1(c)
        v = torch.randint(0, 1 << lk, (Bc * HKV, T, nsv), device=dev, generator=gen)
        b = cbits(lk)
        if b == 4:
            p = (v[..., 0::2] | (v[..., 1::2] << 4)).to(torch.uint8)
        elif b == 8:
            p = v.to(torch.uint8)
        else:
            p = torch.stack([(v & 255), (v >> 8)], -1).to(torch.uint8).flatten(-2)
        planes.append(p.reshape(-1))
        vals.append(v)
    return torch.cat(planes).contiguous(), vals


def dequant(c, codes, tab, Bc, T):
    """fp32 [Bc, Hkv, T, 128]: sum of stages, the last one only on tiles with (t // 16) % 4 < F."""
    S, nsv, d = c["S"], 128 // c["D"], c["D"]
    hh = torch.arange(Bc * HKV, device=codes[0].device) % HKV
    out = torch.zeros(Bc * HKV, T, nsv, d, device=codes[0].device)
    for s in range(S):
        x = tab[hh[:, None, None], codes[s] + toff(c, s)]  # [BH, T, nsv, d]
        if s == S - 1 and c["F"]:
            keep = ((torch.arange(T, device=codes[0].device) // 16) % 4) < c["F"]
            x = x * keep[None, :, None, None]
        out += x
    return out.reshape(Bc, HKV, T, 128)


class Case:
    def __init__(self, c, Bc, T, R, seed=0, dev="cuda"):
        g = torch.Generator(device=dev).manual_seed(seed)
        self.kt, self.ktf = make_tables(c, g, dev)
        self.vt, self.vtf = make_tables(c, g, dev)
        c = dict(DEFAULTS, **c)
        if c["SH"] and c["HB"] > 1:  # S2b (ii): the HB heads of a block share the first head's codebook
            idx = torch.arange(HKV, device=dev) - torch.arange(HKV, device=dev) % c["HB"]
            self.kt, self.ktf = self.kt[idx].contiguous(), self.ktf[idx]
            self.vt, self.vtf = self.vt[idx].contiguous(), self.vtf[idx]
        self.kp, self.kv = [], []
        self.vp, self.vv = [], []
        for _ in range(R):
            p, v = make_codes(c, Bc, T, g, dev)
            self.kp.append(p); self.kv.append(v)  # noqa: E702
            p, v = make_codes(c, Bc, T, g, dev)
            self.vp.append(p); self.vv.append(v)  # noqa: E702
        self.qkv = (torch.randn(Bc, (HKV * G + 2 * HKV) * D, device=dev, generator=g) * 0.5).to(torch.bfloat16)
        self.inv = K.inv_freq_llama(D, device=dev)
        self.Bc, self.T, self.R = Bc, T, R
        fr = (1.0, 0.25, 0.5)[c["F"]]
        per_tok = cbt(c, 0) + sum(cbt(c, s) * (fr if s == c["S"] - 1 else 1.0) for s in range(1, c["S"]))
        if c["S"] == 1:
            per_tok = cbt(c, 0)
        self.bytes = 2 * Bc * HKV * T * per_tok  # code bytes read (K + V)


def plan(c, n, splits):
    u = 16 * (c["NW"] // dict(DEFAULTS, **c)["HB"])
    chunk = -(-(-(-n // splits)) // u) * u
    return -(-n // chunk), chunk


def call(mod, c, cs, r, ctx, ws, spt, chunk, out):
    OP, MP, LP, BM = ws
    mod.run(key(c), cs.qkv, cs.kp[r], cs.vp[r], cs.kt, cs.vt, cs.inv, OP, MP, LP, ctx, chunk, D ** -0.5 * K.LOG2E, spt,
            cs.T, HKV, cs.Bc * HKV)
    KH.combine(ws, spt, out, cs.Bc, HKV, G, M, D)


CASES = ((2, 1000, None), (1, 37, None), (1, 30000, 2))


def check(mod, c):
    worst, det = 0.0, True
    for Bc, ctx, sp in CASES:
        T = -(-(ctx + 1 + 8) // 256) * 256
        cs = Case(c, Bc, T, 1, seed=ctx)
        Kd = dequant(c, cs.kv[0], cs.ktf, Bc, T)
        Vd = dequant(c, cs.vv[0], cs.vtf, Bc, T)
        ref = K.ref_attention(cs.qkv, Kd, Vd, ctx, M, HKV, G, cs.inv).float()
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


def gtime(fn, reps, target_ms=20.0):
    fn()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    s0 = torch.cuda.Stream()
    s0.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s0):
        fn()
    torch.cuda.current_stream().wait_stream(s0)
    with torch.cuda.graph(g):
        fn()
    e0, e1 = torch.cuda.Event(True), torch.cuda.Event(True)
    g.replay()
    e0.record(); g.replay(); e1.record(); torch.cuda.synchronize()  # noqa: E702
    one = max(e0.elapsed_time(e1), 1e-3)
    m = max(1, min(200, math.ceil(target_ms / one)))
    for _ in range(m):
        g.replay()
    ts = []
    for _ in range(reps):
        e0.record()
        for _ in range(m):
            g.replay()
        e1.record()
        torch.cuda.synchronize()
        ts.append(e0.elapsed_time(e1) / m)
    del g
    return statistics.median(ts)


def time_cfg(mod, c, cs, n, splits_list, reps):
    out = torch.empty(B, HKV * G * D, dtype=torch.bfloat16, device="cuda")
    best = None
    for sp in splits_list:
        spt, chunk = plan(c, n, sp)
        ws = K.attn_workspace(B, HKV, G, M, spt)

        def fn():
            for r in range(cs.R):
                call(mod, c, cs, r, n - 1, ws, spt, chunk, out)
        t = gtime(fn, reps) / cs.R * 1e3
        if best is None or t < best["us"]:
            best = dict(us=t, splits=spt, chunk=chunk)
    best["code_TBps"] = cs.bytes * n / cs.T / (best["us"] * 1e-6) / 1e12
    return best


def r_copies(c, n, l2=None):
    l2 = L2_BYTES if l2 is None else l2
    per = 2 * B * HKV * n * sum(cbt(c, s) for s in range(c["S"]))
    return max(2, math.ceil(3 * l2 / per))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["search", "confirm", "l3", "l3c"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--prev", default=None)
    ap.add_argument("--reps", type=int, default=11)
    ap.add_argument("--tol", type=float, default=5e-3)
    ap.add_argument("--cands", default="l2", choices=["l2", "x", "b"],
                    help="x: CANDS_X (above-2-bit follow-up); b: CANDS_B (E11 P2 batch grid)")
    ap.add_argument("--B", type=int, default=4, help="batch (E11 P2; default 4 as before)")
    ap.add_argument("--ns", type=int, nargs="+", default=[32768, 65536, 131072], help="confirm contexts")
    ap.add_argument("--arch", default="9.0", help="E11 xhw: TORCH_CUDA_ARCH_LIST of the build (8.0 A100, 8.9 RTX 4090); "
                    "also sets the smem cap (SMEM_KB) used to pick replicas / mark instances infeasible")
    ap.add_argument("--smem_max", type=int, default=None, help="E11 xhw: per-block smem cap in bytes (default by --arch: "
                    "SMEM_KB; H200 227 KB, A100 166912, RTX 4090 101376; same name as the A100 octopus patch)")
    ap.add_argument("--l2_mb", type=float, default=60, help="E11 xhw: L2 size used for the R cache copies (> 3 x L2)")
    ap.add_argument("--search_n", type=int, default=131072, help="E11 xhw: search context (default 128k as before)")
    ap.add_argument("--build_tag", default=None, help="E11 xhw: build dir / module name (default <stage>_<out stem>); "
                    "the same tag reuses one build across B")
    a = ap.parse_args()
    ARCH = a.arch
    SMEM_CAP = a.smem_max or SMEM_KB[a.arch] * 1024
    L2_BYTES = int(a.l2_mb * 2 ** 20)
    rec = dict(stage=a.stage, started=time.strftime("%F %T"), rows=[], invalid=[])
    if a.arch != "9.0" or a.smem_max or a.l2_mb != 60 or a.search_n != 131072:  # E11 xhw record (absent on the default path)
        rec["xhw"] = dict(arch=a.arch, smem_cap=SMEM_CAP, l2_bytes=L2_BYTES, search_n=a.search_n,
                          gpu=torch.cuda.get_device_name(0), cuda_home=os.environ.get("CUDA_HOME"),
                          torch=torch.__version__, cuda=torch.version.cuda)
    if Path(a.out).exists():
        rec = json.load(open(a.out))
    done = {(r["key"], r["n"]) for r in rec["rows"]}
    cfgs, names = [], {}
    B = a.B  # module-level batch used by Case / time_cfg / r_copies / plan (E11 P2: --B)
    CSET = {k: v + (0,) for k, v in CANDS.items()} if a.cands == "l2" else (CANDS_X if a.cands == "x" else CANDS_B)
    if a.stage == "search":
        for nm, (d, lk, s, f, p, lk2) in CSET.items():
            for nw, sub, stg, mb in itertools.product((4, 8), (1, 2), (2, 4), (255, 128)):
                c = with_replicas(dict(D=d, LK=lk, S=s, F=f, P=p, NW=nw, STG=stg, SUB=sub, RK=1, RV=1, MB=mb, LK2=lk2))
                if SMEM_CAP != 227 * 1024:  # E11 xhw: H200 instances (227 KB replicas) that do not fit this cap
                    c9 = dict(D=d, LK=lk, S=s, F=f, P=p, NW=nw, STG=stg, SUB=sub, RK=1, RV=1, MB=mb, LK2=lk2)
                    r9 = rcap(eb(c9))
                    while r9 >= 1 and smem(dict(c9, RK=r9, RV=r9)) > 227 * 1024:
                        r9 //= 2
                    for div in (1, 2, 4):
                        r = r9 // div
                        if r >= 1 and (div == 1 or r < r9) and smem(dict(c9, RK=r, RV=r)) > SMEM_CAP:
                            k9 = key(dict(c9, RK=r, RV=r))
                            rec["invalid"].append(dict(name=nm, key=k9, smem=smem(dict(c9, RK=r, RV=r)), h200_instance=True,
                                                       why=f"smem > {SMEM_CAP // 1024} KB (H200 search instance)"))
                if c is None:
                    rec["invalid"].append(dict(name=nm, why=f"tables + ring > {SMEM_CAP // 1024} KB at R 1",
                                               cfg=dict(D=d, LK=lk, S=s, F=f, P=p, NW=nw, STG=stg, SUB=sub, MB=mb, LK2=lk2)))
                    continue
                # replicas: the most that fit, and 1/2, 1/4 of it (fewer replicas -> less smem -> more blocks / SM)
                for div in (1, 2, 4):
                    r = c["RK"] // div
                    if r >= 1 and (div == 1 or r < c["RK"]):
                        cc = dict(c, RK=r, RV=r)
                        cfgs.append(cc)
                        names[key(cc)] = nm
        plan_ = [(c, a.search_n) for c in cfgs]
        spl = [4, 8, 16, 32]
    elif a.stage == "l3":
        # Level 3 (SEARCH_SPACE.md §8): S1a replicas x S1b register cap (+ S1c swizzle) x S2a heads per block x S2b
        # table sharing x warps 4 / 8, splits 4 / 8 / 16; the rest at each config's Level 2 best (--prev = l2 confirm)
        prev = json.load(open(a.prev))["rows"]
        for nm in ("d4 K256", "R2 d8 K256 S2", "P0 d8 K256"):
            base = min((r for r in prev if r["name"] == nm and r.get("us") and r["n"] == 131072),
                       key=lambda r: r["us"])["cfg"]
            rcf = 8 if eb(base) == 16 else 16
            lay = [dict(RK=r, RV=r, SW=0) for r in (rcf, rcf // 2, rcf // 4, 1)] + [dict(RK=1, RV=1, SW=1)]
            for ly, mb, (hb, sh), nw in itertools.product(lay, (255, 128, 96, 80, 64),
                                                          ((1, 0), (2, 0), (2, 1), (4, 0), (4, 1)), (4, 8)):
                c = dict(base, **ly, MB=mb, HB=hb, SH=sh, NW=nw)
                if nw % hb:
                    continue
                if smem(c) > SMEM_CAP:
                    rec["invalid"].append(dict(name=nm, key=key(c), why=f"smem {smem(c)} B > {SMEM_CAP // 1024} KB"))
                    continue
                cfgs.append(c)
                names[key(c)] = nm
        plan_ = [(c, 131072) for c in cfgs]
        spl = [4, 8, 16]
    elif a.stage == "l3c":
        # top 5 per config of the l3 search at 32k / 64k / 128k (fresh process; run twice)
        prev = json.load(open(a.prev))["rows"]
        for nm in ("d4 K256", "R2 d8 K256 S2", "P0 d8 K256"):
            rs = sorted((r for r in prev if r["name"] == nm and r.get("us") and r["n"] == 131072), key=lambda r: r["us"])
            for r in rs[:5]:
                cfgs.append(r["cfg"])
                names[r["key"]] = nm
        plan_ = [(c, n) for n in (32768, 65536, 131072) for c in cfgs]
        spl = [4, 8, 16]
    else:
        prev = json.load(open(a.prev))["rows"]
        for nm in CSET:
            rs = [r for r in prev if r.get("name") == nm and r.get("us")]
            if rs:
                b = min(rs, key=lambda r: r["us"])
                cfgs.append(b["cfg"])
                names[b["key"]] = nm
        plan_ = [(c, n) for n in a.ns for c in cfgs]
        spl = [2, 4, 8, 12, 16, 24, 32]
    cfgs = list({key(c): c for c in cfgs}.values())
    print(f"[L2 {a.stage}] {len(cfgs)} instances", flush=True)
    t0 = time.time()
    mod = build(cfgs, a.build_tag or f"{a.stage}_{Path(a.out).stem}")
    print(f"[L2] build {time.time() - t0:.0f} s", flush=True)
    checked = {}
    cs, cs_key = None, None
    for c, n in plan_:
        k = key(c)
        if (k, n) in done:
            continue
        row = dict(key=k, name=names[k], cfg=c, n=n, bits=bits(c), smem=smem(c))
        t1 = time.time()
        try:
            regs, sm, e, loc = mod.attr(k)
            row["regs"] = regs
            row["local_bytes"] = loc
            if k not in checked:
                checked[k] = check(mod, c)
            err, det = checked[k]
            row.update(rel=err, det=det)
            if err <= a.tol and det:
                ck = (c["D"], c["LK"], c["S"], c["F"], c["P"], n)
                if cs_key != ck:
                    cs = None
                    torch.cuda.empty_cache()
                    T = -(-n // 256) * 256
                    cs = Case(c, B, T, r_copies(c, n))
                    cs_key = ck
                row.update(time_cfg(mod, c, cs, n, spl, a.reps))
            else:
                row["fail"] = f"accuracy rel {err:.2e} det {det}"
        except Exception as ex:
            row["fail"] = "error: " + traceback.format_exception_only(ex)[-1][:300]
        row["sec"] = round(time.time() - t1, 1)
        rec["rows"].append(row)
        json.dump(rec, open(a.out, "w"), indent=1)
        print(json.dumps({x: row.get(x) for x in ("name", "key", "n", "us", "splits", "rel", "regs", "fail")}), flush=True)
    rec["done"] = True
    rec["finished"] = time.strftime("%F %T")
    json.dump(rec, open(a.out, "w"), indent=1)
    print(f"[L2 {a.stage}] done {time.strftime('%T')}", flush=True)
