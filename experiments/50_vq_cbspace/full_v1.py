"""E11 C1 kernel search, protocol "full_v1" (user decision 2026-12-01): equal-budget, wider search of every template at
ONE workload (128k B4), then a check at all workloads, a cross-template transfer matrix and (in full_v1_report.py) a
throughput conversion. Reuses l4.py (kernel build, accuracy check, timing; l4.py itself is unchanged).

Templates: d4 K256, d4 K128, d4 K64, R2 d8 K256 S2, P0 d8 K256. fp16 tables (CB8 0), SC 1, block mean E0 >= 1, K <= 256.
Search workload: n 131072, B 4 (Hkv 8, G 4, M 1); every instance times splits 1-64 and keeps the best (best split
recorded). Accuracy as l4.py: fp32 reference, rel <= 5e-3 (ACC16 vs the emulated reference, same tol), two runs
bit-identical; only passing instances are timed.

Stages (launcher order run_full_v1.sh: s1 s2 s3 s4 confirm cross rand):
  s1      full factorial of the core knobs per template: NW {4, 8, 16} x SUB {1, 2, 4} x STG {2, 3, 4} x replicas
          RK = RV in {1, 2, 4, 8, 16, 32} (powers of two, every value whose smem fits; above the conflict-free cap
          included) x MB {64, 80, 96, 128, 255}; elements off (E0a, AG / KL / ACC16 / QS / OC / PS / FC 0)
  s2      2^9 = 512 combinations of LD LZ JS IL A32 TF QP RS and E0 (a / b) at each of the top-4 s1 configs; JS at
          SUB 1 and STG != 2 with LD are meaningless (collapse onto another combination): counted, timed once
  s3      AG {0, 1, 2} x KL {0, 1} (KL only with AG >= 1; AG 0 KL 1 counted as skipped) x ACC16 {0, 1} x QS {0, 1} x OC
          {0} + every OC in 2..8 that NW / smem / threads allow with the register cap fitted to 64 K / (OC NW 32) >= 64
          (MB lowered, recorded); at the top-4 s2 configs. AG2 forces R x entry bytes = 128 (replicas set, recorded)
  s4      FC {0, 1} x PS {0, 1} at the top-4 s3 configs
  confirm top-5 per template by the 128k B4 search time (s1-s4 rows) at all 8 workloads (32k / 128k x B 1 / 2 / 4 / 8),
          reps 11; run twice in fresh processes (--run 1 / 2)
  cross   every ordered pair (A -> B) of templates at 128k B4: B with A's confirmed best schedule (all fields except
          D / LK / S), mapping (i) same knobs, (ii) budget-relative (replicas = the same fraction of the max power of
          two that fits up to the conflict-free cap, AG2 rule applied); infeasible pairs recorded with the reason; diagonal included (denominator);
          run twice (--run 1 / 2), reps 11
  rand    800 configs per template drawn uniformly (rejection sampling, fixed seed) from the joint valid canonical space
          of all the axes above; timed at 128k B4 in rounds that interleave the templates, so a cut leaves balanced
          partial samples (--deadline stops between rounds)
Files (--outdir, default results/E11/c1l5/raw): plan_<stage>.json (instances per template + skipped / infeasible counts
and reasons, centres), search.jsonl (s1-s4 + rand rows at the search workload, one line per instance, resumable),
confirm<run>.jsonl, cross<run>.jsonl, *.pending (crash marker: an instance whose process died is recorded as failed on
restart). Every timed row has 'budget' = per-SM (table smem share, staging + other smem share, register-file share) at
the resident blocks of its best split, as results/E11/onchip/budget.md (c).
Usage: python full_v1.py --stage s1 [--dry] [--arch 9.0]   (EMPTY GPU, env nestvq_fi)
"""
import argparse
import hashlib
import itertools
import json
import math
import os
import random
import sys
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import l4 as L4  # noqa: E402

TPLS = list(L4.TPL)  # name -> (D, LK, S)
NW_V, SUB_V, STG_V, R_V, MB_V = (4, 8, 16), (1, 2, 4), (2, 3, 4), (1, 2, 4, 8, 16, 32), (64, 80, 96, 128, 255)
EL = L4.E1  # LD LZ JS IL A32 TF QP RS
E0_V = (1, 2)
AGKL = ((0, 0), (1, 0), (1, 1), (2, 0), (2, 1))
OC_V = (2, 3, 4, 5, 6, 7, 8)
OC_MINREG = 64  # lowest register cap an OC fit may set (= the lowest MB of the s1 grid)
SEARCH_WL = (131072, 4)
WL8 = [(n, b) for n in (32768, 131072) for b in (1, 2, 4, 8)]
TOPK = dict(s2=4, s3=4, s4=4, confirm=5)
RAND_N, SEED = 800, 20261201
SCHED_F = ("NW", "STG", "SUB", "RK", "RV", "MB", "LD", "LZ", "JS", "IL", "A32", "TF", "QP", "RS", "PS", "FC", "SC", "E0",
           "AG", "KL", "OC", "AB", "CB8", "ACC16", "QS")  # schedule = every field except D / LK / S
SEC_PER_INST = 2.4  # H200 timing estimate per instance at 128k B4 (supervisor; all splits)
STICKY = ("illegal memory access", "unspecified launch failure", "misaligned address", "illegal instruction",
          "an illegal", "CUDA error: device-side assert")
STAGES = ("s1", "s2", "s3", "s4", "confirm", "cross", "rand")


def base(nm, **kw):
    d, lk, s = L4.TPL[nm]
    c = dict(D=d, LK=lk, S=s, NW=16, STG=2, SUB=2, RK=16, RV=16, MB=128, **{e: 0 for e in EL}, PS=0, FC=0, SC=1, E0=1,
             **{f: 0 for f in L4.NEWF})
    c.update(kw)
    return c


def eb(c):
    return L4.ebytes(c)


def tname(nm):
    return nm.split()[0] + nm.split()[1]


# ------------------------------------------------------------------------------------------------ validity
def meaningless(c):
    """reasons why c is not the canonical form of its behaviour (the kernel ignores the field)"""
    r = []
    if c["JS"] and c["SUB"] == 1:
        r.append("JS at SUB 1")
    if c["LD"] and c["STG"] != 2:
        r.append("STG with LD (no ring)")
    if c["KL"] and not c["AG"]:
        r.append("KL without AG")
    return r


def oc_fit(c, oc):
    """(ok, reason) of OC = oc for c with the register cap fitted (MB lowered to 64 K / (oc NW 32) when above)"""
    cap = L4.occ_cap(c["NW"], oc)
    if cap < OC_MINREG:
        return False, f"OC {oc}: register cap {cap} < {OC_MINREG}"
    lim = L4.LIM[L4.ARCH]
    sm_oc = L4.smem(c) - (16 * 1028 - 16 * 130 if c["E0"] == 2 else 0)
    if oc * (sm_oc + 1024) > lim["sm"]:
        return False, f"OC {oc}: smem {oc} x {sm_oc + 1024} > {lim['sm']}"
    if oc * c["NW"] * 32 > lim["thr"]:
        return False, f"OC {oc}: threads {oc * c['NW'] * 32} > {lim['thr']}"
    if oc > lim["nblk"]:
        return False, f"OC {oc}: > {lim['nblk']} blocks / SM"
    return True, ""


def infeasible(c):
    """rule-based infeasibility before compiling (smem, AG2 replica rule, OC fit / register cap); '' if legal"""
    lim = L4.LIM[L4.ARCH]
    if c["AG"] == 2 and not (c["RK"] * eb(c) == 128 and c["RV"] * eb(c) == 128):
        return f"AG2 needs R x entry bytes = 128 (R {c['RK']} x {eb(c)})"
    if L4.smem(c) > lim["blk"]:
        return f"smem {L4.smem(c)} > {lim['blk']} per block"
    if c["OC"]:
        okk, why = oc_fit(c, c["OC"])
        if not okk:
            return why
        if c["MB"] > L4.occ_cap(c["NW"], c["OC"]):
            return f"OC {c['OC']}: MB {c['MB']} > register cap {L4.occ_cap(c['NW'], c['OC'])}"
    if not L4.ok(c):
        return "l4.ok() false"
    return ""


def why_cat(why):
    """category of an infeasible() reason (for counts)"""
    if why.startswith("AG2"):
        return "AG2 replica rule"
    if why.startswith("smem"):
        return "smem per block"
    if why.startswith("OC"):
        return "OC " + why.split(": ")[1].split()[0]
    return why


def canon(c):
    """collapse meaningless fields (JS at SUB 1 -> 0, STG with LD -> 2, KL without AG -> 0)"""
    c = dict(c)
    if c["SUB"] == 1:
        c["JS"] = 0
    if c["LD"]:
        c["STG"] = 2
    if not c["AG"]:
        c["KL"] = 0
    return c


# ------------------------------------------------------------------------------------------------ budget vector
def budget(c, regs, splits, n, B, sms):
    """per-SM budget held by the resident blocks at the launched split: (table smem share, staging + other smem share,
    register-file share), resident blocks nb (occupancy rules of experiments/65_onchip_budget/budget_lib.py) and nb_eff
    = min(nb, ceil(grid / SMs))"""
    lim = L4.LIM[L4.ARCH]
    K_ = 1 << c["LK"]
    tab = L4.tab_bytes(c)  # (12-02: stage-2 K of the LK2 opt-in; the same value as before otherwise)
    if c["AG"] != 2:
        tab = (tab + 15) // 16 * 16
    spt, chunk = L4.plan(c, n, splits)
    sm_rt = L4.smem(c) - (16 * 1028 - 16 * (chunk // 128 + 2) if c["E0"] == 2 else 0)
    rw = -(-regs * 32 // 256) * 256
    nb = min(lim["sm"] // (sm_rt + 1024), (65536 // rw) // c["NW"] if rw else lim["nblk"], lim["thr"] // (32 * c["NW"]),
             lim["nblk"])
    grid = B * L4.HKV * spt
    if c["PS"]:
        grid = min(grid, sms * max(nb, 1))
    ne = max(min(nb, math.ceil(grid / sms)), 1)
    return dict(tab=ne * tab / lim["sm"], other=ne * (sm_rt - tab + 1024) / lim["sm"], regs=ne * rw * c["NW"] / 65536,
                nb=nb, nb_eff=ne, smem_rt=sm_rt, grid=grid)


# ------------------------------------------------------------------------------------------------ store
class Store:
    """append-only jsonl of measured rows keyed (key, n, B); a .pending marker names the instance being measured, so a
    process that dies inside it (sticky CUDA error) has that instance recorded as failed on restart."""

    def __init__(self, path):
        self.path, self.pend = Path(path), Path(str(path) + ".pending")
        self.rows = {}
        if self.path.exists():
            for ln in open(self.path):
                if ln.strip():
                    r = json.loads(ln)
                    self.rows[(r["key"], r["n"], r["B"])] = r
        if self.pend.exists():
            p = json.loads(self.pend.read_text())
            if (p["key"], p["n"], p["B"]) not in self.rows:
                self.add(dict(p, fail="error: process died while measuring this instance (crash marker)", cat="crash"))
            self.pend.unlink()

    def add(self, row):
        self.rows[(row["key"], row["n"], row["B"])] = row
        with open(self.path, "a") as f:
            f.write(json.dumps(row, separators=(",", ":")) + "\n")

    def pending(self, row):
        self.pend.write_text(json.dumps(row))

    def clear(self):
        if self.pend.exists():
            self.pend.unlink()

    def get(self, k, n, B):
        return self.rows.get((k, n, B))


# ------------------------------------------------------------------------------------------------ build / measure
def build_robust(cfgs, tag, chunk=60, log=print):
    """compile cfgs in modules of `chunk` instances (L4.build, 3 per TU, ninja with MAX_JOBS = L4_JOBS); a module that
    fails is split down to single instances, whose error is returned. Returns ({key: module}, {key: compile error})."""
    mods, errs = {}, {}

    def go(cs):
        h = hashlib.md5("|".join(sorted(L4.key(c) for c in cs)).encode()).hexdigest()[:10]
        try:
            m = L4.build(cs, f"fv1_{tag}_{h}")
            for c in cs:
                mods[L4.key(c)] = m
        except Exception as ex:  # noqa: BLE001
            if len(cs) == 1:
                errs[L4.key(cs[0])] = "compile: " + str(ex).strip().splitlines()[-1][:300]
                log(f"[fv1 build] compile failed {L4.key(cs[0])}: {errs[L4.key(cs[0])]}")
            else:
                h_ = max(1, len(cs) // 4) if len(cs) > 4 else 1
                for i in range(0, len(cs), h_):
                    go(cs[i:i + h_])
    t0 = time.time()
    for i in range(0, len(cfgs), chunk):
        go(cfgs[i:i + chunk])
        log(f"[fv1 build] {tag}: {min(i + chunk, len(cfgs))} / {len(cfgs)} compiled, {time.time() - t0:.0f} s")
    return mods, errs


def measure(mods, errs, items, store, wl, reps, tag, a, extra=None):
    """time every (name, cfg) of items at every workload of wl (skips rows already in store); returns nothing (rows in
    store). extra: {key: dict} merged into the row (e.g. cross mapping info)."""
    import torch
    sms = torch.cuda.get_device_properties(0).multi_processor_count
    by_tpl = {}
    for nm, c in items:
        by_tpl.setdefault(nm, []).append(c)
    checked = {}
    for nm, cs_ in by_tpl.items():
        for n, b in wl:
            cs = None
            for c in cs_:
                k = L4.key(c)
                if store.get(k, n, b):
                    continue
                row = dict(key=k, name=nm, cfg=c, n=n, B=b, tag=tag, smem=L4.smem(c))
                row.update((extra or {}).get(k, {}))
                t1 = time.time()
                if k in errs:
                    row.update(fail=errs[k], cat="compile")
                    store.add(row)
                    continue
                mod = mods[k]
                store.pending(row)
                try:
                    regs, _, _, loc = mod.attr(k)
                    row.update(regs=regs, local_bytes=loc)
                    if regs * c["NW"] * 32 > 65536:
                        row.update(fail=f"launch: {regs} regs x {c['NW'] * 32} threads > 64 K per block", cat="launch")
                    else:
                        if k not in checked:
                            checked[k] = L4.check(mod, c)
                        err, det = checked[k]
                        row.update(rel=err, det=det)
                        if k in L4.CHK:
                            row["px"] = L4.CHK[k]
                        if err <= a.tol and det:
                            if cs is None:
                                torch.cuda.empty_cache()
                                cs = L4.Case(dict(c, E0=1), b, -(-n // 256) * 256, L4.r_copies(dict(c, E0=1), b, n))
                            row.update(L4.time_cfg(mod, c, cs, n, reps))
                            row["budget"] = budget(c, regs, row["splits"], n, b, sms)
                        else:
                            row.update(fail=f"accuracy rel {err:.2e} det {det}", cat="accuracy")
                except Exception as ex:  # noqa: BLE001
                    msg = traceback.format_exception_only(ex)[-1][:300]
                    row.update(fail="error: " + msg, cat="launch" if "launch" in msg or "resources" in msg else "error")
                    if any(x in msg for x in STICKY):  # the CUDA context is dead: record, exit, the launcher restarts
                        row.update(cat="crash", sec=round(time.time() - t1, 2))
                        store.add(row)
                        store.clear()
                        print(f"[fv1] sticky CUDA error in {k}: {msg} -> exit 3 (restart resumes)", flush=True)
                        os._exit(3)
                row["sec"] = round(time.time() - t1, 2)
                store.add(row)
                store.clear()
                print(json.dumps({x: row.get(x) for x in ("name", "tag", "n", "B", "us", "splits", "rel", "regs", "fail")}),
                      flush=True)
            del cs


def run_items(items, store, wl, reps, tag, a):
    """build what is missing in store, then measure. Chunks of a.chunk instances; with a.overlap (default) one builder
    thread compiles chunk i + 1.. (nvcc subprocesses, <= L4_JOBS) while chunk i is timed on the GPU (the GPU sees only our
    kernels; the CPU runs the compiles), else build everything first."""
    from concurrent.futures import ThreadPoolExecutor
    items = list({L4.key(c): (nm, c) for nm, c in items}.values())
    todo = [(nm, c) for nm, c in items if any(not store.get(L4.key(c), n, b) for n, b in wl)]
    if not todo:
        return
    t0, ch = time.time(), a.chunk
    chunks = [todo[i:i + ch] for i in range(0, len(todo), ch)]
    tg = f"{tag}_{L4.ARCH.replace('.', '')}"
    with ThreadPoolExecutor(max_workers=1) as ex:
        if a.overlap:
            futs = [ex.submit(build_robust, [c for _, c in cs], tg, ch) for cs in chunks]
        else:
            futs = [ex.submit(build_robust, [c for _, c in todo], tg, ch)]
            futs[0].result()
        for i, cs in enumerate(chunks):
            mods, errs = futs[i if a.overlap else 0].result()
            t1 = time.time()
            measure(mods, errs, cs, store, wl, reps, tag, a)
            print(f"[fv1 {tag}] chunk {i + 1} / {len(chunks)}: {len(cs)} instances timed in {time.time() - t1:.0f} s, "
                  f"elapsed {time.time() - t0:.0f} s", flush=True)


# ------------------------------------------------------------------------------------------------ plans
def plan_s1(nm):
    inst, inf = [], []
    for nw, sub, stg, r, mb in itertools.product(NW_V, SUB_V, STG_V, R_V, MB_V):
        c = base(nm, NW=nw, SUB=sub, STG=stg, RK=r, RV=r, MB=mb)
        why = infeasible(c)
        (inf.append(dict(key=L4.key(c), why=why)) if why else inst.append(c))
    return dict(grid=len(NW_V) * len(SUB_V) * len(STG_V) * len(R_V) * len(MB_V), instances=inst, infeasible=inf)


def plan_s2(nm, centres):
    inst, inf, coll = {}, [], 0
    for c0 in centres:
        for bits in itertools.product((0, 1), repeat=len(EL)):
            for e0 in E0_V:
                c = dict(c0, **dict(zip(EL, bits)), E0=e0)
                if meaningless(c):
                    coll += 1
                    c = canon(c)
                k = L4.key(c)
                if k in inst or any(x["key"] == k for x in inf):
                    continue
                why = infeasible(c)
                (inf.append(dict(key=k, why=why)) if why else inst.__setitem__(k, c))
    return dict(grid=len(centres) * 512, collapsed=coll, instances=list(inst.values()), infeasible=inf)


def plan_s3(nm, centres):
    inst, inf, skipped, notes = {}, [], {}, {}
    for c0 in centres:
        for (ag, kl), acc, qs in itertools.product(((0, 0), (0, 1), (1, 0), (1, 1), (2, 0), (2, 1)), (0, 1), (0, 1)):
            if kl and not ag:
                skipped["KL without AG"] = skipped.get("KL without AG", 0) + 1
                continue
            c = dict(c0, AG=ag, KL=kl, ACC16=acc, QS=qs, OC=0)
            note = {}
            if ag == 2 and c["RK"] * eb(c) != 128:
                note["ag2_r_forced"] = f"{c['RK']} -> {128 // eb(c)}"
                c["RK"] = c["RV"] = 128 // eb(c)
            ocs = [0]
            for oc in OC_V:
                okk, why = oc_fit(c, oc)
                if okk:
                    ocs.append(oc)
                else:
                    kk = f"OC not allowed ({why_cat(why)})"
                    skipped[kk] = skipped.get(kk, 0) + 1
            for oc in ocs:
                x = dict(c, OC=oc)
                nt = dict(note)
                if oc and x["MB"] > L4.occ_cap(x["NW"], oc):
                    nt["mb_fitted"] = f"{x['MB']} -> {L4.occ_cap(x['NW'], oc)}"
                    x["MB"] = L4.occ_cap(x["NW"], oc)
                k = L4.key(x)
                if k in inst or any(y["key"] == k for y in inf):
                    continue
                why = infeasible(x)
                if why:
                    inf.append(dict(key=k, why=why, **nt))
                else:
                    inst[k] = x
                    if nt:
                        notes[k] = nt
    return dict(skipped=skipped, instances=list(inst.values()), infeasible=inf, notes=notes)


def plan_s4(nm, centres):
    inst, inf = {}, []
    for c0 in centres:
        for fc, ps in itertools.product((0, 1), (0, 1)):
            c = dict(c0, FC=fc, PS=ps)
            k = L4.key(c)
            if k in inst:
                continue
            why = infeasible(c)
            (inf.append(dict(key=k, why=why)) if why else inst.__setitem__(k, c))
    return dict(instances=list(inst.values()), infeasible=inf)


def draw(rng, nm):
    c = base(nm, NW=rng.choice(NW_V), SUB=rng.choice(SUB_V), STG=rng.choice(STG_V), MB=rng.choice(MB_V))
    r = rng.choice(R_V)
    c.update(RK=r, RV=r, **{e: rng.randint(0, 1) for e in EL}, E0=rng.choice(E0_V), AG=rng.choice((0, 1, 2)),
             KL=rng.randint(0, 1), ACC16=rng.randint(0, 1), QS=rng.randint(0, 1), OC=rng.choice((0,) + OC_V),
             FC=rng.randint(0, 1), PS=rng.randint(0, 1))
    return c


def plan_rand(nm, n=RAND_N, seed=SEED):
    """n distinct configs drawn uniformly from the product of the axis value sets, rejected unless canonical and legal
    (= uniform over the valid canonical space); rejections counted by first reason and by every reason"""
    rng = random.Random(f"{seed}|{nm}")
    seen, out, first, every, draws = set(), [], {}, {}, 0
    while len(out) < n and draws < 200000:
        draws += 1
        c = draw(rng, nm)
        rs = meaningless(c)
        why = infeasible(c)
        if why:
            rs.append(why_cat(why))
        k = L4.key(c)
        if not rs and k in seen:
            rs.append("duplicate")
        if rs:
            first[rs[0]] = first.get(rs[0], 0) + 1
            for x in rs:
                every[x] = every.get(x, 0) + 1
            continue
        seen.add(k)
        out.append(c)
    return dict(seed=f"{seed}|{nm}", draws=draws, accepted=len(out), reject_first=first, reject_any=every, instances=out)


# ------------------------------------------------------------------------------------------------ selection helpers
def stage_keys(outdir, st):
    p = Path(outdir) / f"plan_{st}.json"
    if not p.exists():
        return None
    d = json.load(open(p))
    return {nm: [L4.key(c) for c in v["instances"]] for nm, v in d["tpl"].items()}, d


def top(store, nm, keys, k, wl=SEARCH_WL):
    rows = [store.get(x, *wl) for x in keys]
    rows = sorted([r for r in rows if r and r.get("us")], key=lambda r: r["us"])
    return [r["cfg"] for r in rows[:k]]


def sched(c):
    return {f: c.get(f, 0) for f in SCHED_F}


def rmax(c):
    """largest replica count in R_V, at most the conflict-free cap (l4.rcap: 16 for d4, 8 for d8 fp16 entries; more
    replicas cannot remove bank conflicts), whose instance (other fields of c) is legal"""
    best = None
    for r in [x for x in R_V if x <= L4.rcap(c)]:
        if not infeasible(dict(c, RK=r, RV=r, AG=0 if c["AG"] == 2 else c["AG"])):
            best = r
    return best


def map_cross(ca, nb, mode):
    """A's schedule ca on template nb: (cfg, info) or (None, reason)"""
    d, lk, s = L4.TPL[nb]
    c = dict(sched(ca), D=d, LK=lk, S=s)
    info = dict(mapping=mode)
    if mode == "rel":
        if c["AG"] == 2:
            r = 128 // eb(c)
            info["r_rule"] = "AG2: R x entry bytes = 128"
        else:
            ra, rb = rmax(ca), rmax(c)
            if ra is None or rb is None:
                return None, f"no replica count fits ({'A' if ra is None else 'B'})"
            frac = ca["RK"] / ra
            r = max(1, int(rb * frac))
            info["r_rule"] = f"R_A / R_max_A = {ca['RK']} / {ra}; R_max_B {rb}"
        info["r_map"] = f"{ca['RK']} -> {r}"
        c["RK"] = c["RV"] = r
    if c["OC"] and c["MB"] > L4.occ_cap(c["NW"], c["OC"]):
        c["MB"] = L4.occ_cap(c["NW"], c["OC"])
    why = infeasible(c)
    if why:
        return None, why
    return c, info


def confirm_best(outdir, nm, wl=SEARCH_WL):
    """template's best key at wl by the mean over the confirm runs (both runs required when both exist)"""
    runs = [Store(p) for p in sorted(Path(outdir).glob("confirm[0-9].jsonl"))]
    acc = {}
    for st in runs:
        for (k, n, b), r in st.rows.items():
            if r["name"] == nm and (n, b) == wl and r.get("us"):
                acc.setdefault(k, []).append((r["us"], r["cfg"]))
    if not acc:
        return None
    nr = max(len(v) for v in acc.values())
    acc = {k: v for k, v in acc.items() if len(v) == nr}
    k = min(acc, key=lambda x: sum(u for u, _ in acc[x]) / len(acc[x]))
    return acc[k][0][1]


# ------------------------------------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=STAGES)
    ap.add_argument("--outdir", default=str(HERE.parent.parent / "results" / "E11" / "c1l5" / "raw"))
    ap.add_argument("--arch", default="9.0", choices=sorted(L4.LIM))
    ap.add_argument("--tpl", nargs="*", default=TPLS, help="names, spaces optional (d4K256 R2d8K256S2)")
    ap.add_argument("--dry", action="store_true", help="plan only (counts); s2-s4 without earlier results use stand-in centres")
    ap.add_argument("--reps", type=int, default=7)
    ap.add_argument("--tol", type=float, default=5e-3)
    ap.add_argument("--run", type=int, default=1, help="confirm / cross: run index (fresh process each)")
    ap.add_argument("--wl", default=None, help="smoke: search workload n:B (default 131072:4)")
    ap.add_argument("--wl8", default=None, help="smoke: confirm workloads n:B,n:B")
    ap.add_argument("--limit", type=int, default=0, help="smoke: at most N instances per template (seeded sample)")
    ap.add_argument("--match", nargs="*", default=[], help="smoke: keep instances whose key contains all substrings")
    ap.add_argument("--rand_n", type=int, default=RAND_N)
    ap.add_argument("--rand_round", type=int, default=50, help="rand: draws per template per round")
    ap.add_argument("--deadline", default=None, help="rand: 'YYYY-mm-dd HH:MM' local; stop between rounds after it")
    ap.add_argument("--pairs", type=int, default=0, help="smoke: at most N cross pairs (off-diagonal)")
    ap.add_argument("--chunk", type=int, default=60, help="instances per compiled module / timing chunk")
    ap.add_argument("--no_overlap", dest="overlap", action="store_false", help="compile everything before timing")
    ap.add_argument("--topk", type=int, default=0, help="smoke: override the top-k of s2 / s3 / s4 / confirm")
    a = ap.parse_args()
    L4.ARCH = a.arch
    a.tpl = [next(nm for nm in TPLS if nm.replace(" ", "") == t.replace(" ", "")) for t in a.tpl]  # 'd4K256' = 'd4 K256'
    out = Path(a.outdir)
    out.mkdir(parents=True, exist_ok=True)
    swl = tuple(int(x) for x in a.wl.split(":")) if a.wl else SEARCH_WL
    wl8 = [tuple(int(x) for x in w.split(":")) for w in a.wl8.split(",")] if a.wl8 else WL8
    tk = {k: (a.topk or v) for k, v in TOPK.items()}
    a.tol_px = a.tol
    t_start = time.time()
    meta = dict(protocol="full_v1", arch=a.arch, search_wl=list(swl), started=time.strftime("%F %T"), reps=a.reps,
                tol=a.tol, smoke=dict(limit=a.limit, match=a.match, wl=a.wl, wl8=a.wl8, topk=a.topk, pairs=a.pairs))

    def shrink(nm, cs):
        if a.match:
            cs = [c for c in cs if all(m in L4.key(c) for m in a.match)]
        if a.limit and len(cs) > a.limit:
            cs = random.Random(f"limit|{nm}|{a.stage}").sample(cs, a.limit)
        return cs

    if a.stage in ("s1", "s2", "s3", "s4", "rand"):
        store = None if a.dry else Store(out / "search.jsonl")
        plan = dict(meta, stage=a.stage, tpl={})
        prev_st = {"s2": "s1", "s3": "s2", "s4": "s3"}.get(a.stage)
        prev = stage_keys(out, prev_st) if prev_st else None
        if a.stage == "rand":
            for nm in a.tpl:
                p = plan_rand(nm, a.rand_n)
                p["instances"] = shrink(nm, p["instances"])
                plan["tpl"][nm] = p
        else:
            for nm in a.tpl:
                if a.stage == "s1":
                    p = plan_s1(nm)
                else:
                    if prev is not None and store is not None and nm in prev[0]:
                        cents = top(store, nm, prev[0][nm], tk[a.stage], swl)
                        src = "measured"
                    else:  # dry without earlier results: stand-in centres = seeded sample of the earlier stage's plan
                        pool = (plan_s1(nm)["instances"] if a.stage == "s2" else
                                plan_s2(nm, random.Random(f"dry|{nm}").sample(plan_s1(nm)["instances"], 4))["instances"])
                        if a.stage == "s4":
                            pool = plan_s3(nm, random.Random(f"dry3|{nm}").sample(pool, 4))["instances"]
                        cents = random.Random(f"dry|{nm}|{a.stage}").sample(pool, min(4, len(pool)))
                        src = "dry stand-in (seeded sample of the earlier stage's plan)"
                    fn = {"s2": plan_s2, "s3": plan_s3, "s4": plan_s4}[a.stage]
                    p = fn(nm, cents)
                    p["centres"] = [L4.key(c) for c in cents]
                    p["centres_src"] = src
                p["instances"] = shrink(nm, p["instances"])
                plan["tpl"][nm] = p
        tot = 0
        for nm, p in plan["tpl"].items():
            ni = len(p["instances"])
            tot += ni
            extra = {k: p[k] for k in ("grid", "collapsed", "skipped", "draws", "reject_first") if k in p}
            print(f"[fv1 {a.stage}] {nm}: {ni} instances, {len(p.get('infeasible', []))} infeasible by rule "
                  f"{json.dumps(extra)}", flush=True)
        print(f"[fv1 {a.stage}] total {tot} instances; H200 timing estimate {tot * SEC_PER_INST / 3600:.2f} h "
              f"({SEC_PER_INST} s / instance, compile extra)", flush=True)
        if a.dry:
            json.dump(plan, open(out / f"dryplan_{a.stage}.json", "w"), indent=0)
            return
        if not (out / f"plan_{a.stage}.json").exists():  # the plan is fixed at the first (non-dry) start: resume keeps it
            json.dump(plan, open(out / f"plan_{a.stage}.json", "w"), indent=0)
        plan = json.load(open(out / f"plan_{a.stage}.json"))
        items = [(nm, c) for nm, p in plan["tpl"].items() for c in p["instances"]]
        if a.stage != "rand":
            run_items(items, store, [swl], a.reps, a.stage, a)
        else:  # rounds interleave the templates (a cut leaves balanced partial samples)
            dl = time.mktime(time.strptime(a.deadline, "%Y-%m-%d %H:%M")) if a.deadline else None
            per = {nm: p["instances"] for nm, p in plan["tpl"].items()}
            nmax = max(len(v) for v in per.values())
            for j in range(0, nmax, a.rand_round):
                if dl and time.time() > dl:
                    print(f"[fv1 rand] deadline {a.deadline} passed: stop before round {j // a.rand_round}", flush=True)
                    break
                its = [(nm, c) for nm, v in per.items() for c in v[j:j + a.rand_round]]
                run_items(its, store, [swl], a.reps, f"rand{j // a.rand_round}", a)
    elif a.stage == "confirm":
        search = Store(out / "search.jsonl")
        items = []
        sel = {}
        for nm in a.tpl:
            ks = []
            for st in ("s1", "s2", "s3", "s4"):
                x = stage_keys(out, st)
                if x and nm in x[0]:
                    ks += x[0][nm]
            cs = top(search, nm, list(dict.fromkeys(ks)), tk["confirm"], swl)
            sel[nm] = [L4.key(c) for c in cs]
            items += [(nm, c) for c in cs]
        json.dump(dict(meta, stage="confirm", selected=sel), open(out / f"confirm{a.run}.sel.json", "w"), indent=1)
        print(f"[fv1 confirm] {len(items)} instances x {len(wl8)} workloads", flush=True)
        if not a.dry:
            a.overlap = False  # confirm: compile first, time with no compile running
            run_items(items, Store(out / f"confirm{a.run}.jsonl"), wl8, 11, f"confirm{a.run}", a)
    elif a.stage == "cross":
        best = {nm: confirm_best(out, nm, swl) for nm in a.tpl}
        items, extra, inf = [], {}, []
        pairs = [(x, y) for x in a.tpl for y in a.tpl]
        if a.pairs:
            off = [(x, y) for x, y in pairs if x != y][:a.pairs]
            pairs = [(x, x) for x in a.tpl] + off
        for ta, tb in pairs:
            if best.get(ta) is None:
                inf.append(dict(a=ta, b=tb, why="A has no confirmed best"))
                continue
            for mode in ("same", "rel"):
                if ta == tb and mode == "rel":
                    continue
                c, info = map_cross(best[ta], tb, mode)
                if c is None:
                    inf.append(dict(a=ta, b=tb, mapping=mode, why=info))
                    continue
                items.append((tb, c))
                e = extra.setdefault(L4.key(c), dict(cross=[]))
                e["cross"].append(dict(a=ta, b=tb, **info))
        json.dump(dict(meta, stage="cross", best={k: (L4.key(v) if v else None) for k, v in best.items()},
                       best_cfg=best, infeasible=inf, pairs=[dict(a=x, b=y) for x, y in pairs],
                       instances={k: v["cross"] for k, v in extra.items()}),
                  open(out / f"cross{a.run}.plan.json", "w"), indent=1)
        print(f"[fv1 cross] {len(items)} instance-mappings, {len(inf)} infeasible", flush=True)
        if not a.dry:
            st = Store(out / f"cross{a.run}.jsonl")
            items = list({L4.key(c): (nm, c) for nm, c in items}.values())
            todo = [(nm, c) for nm, c in items if not st.get(L4.key(c), *swl)]
            if todo:  # few instances: build first, then time (no compile during these timings)
                mods, errs = build_robust([c for _, c in todo], f"cross_{L4.ARCH.replace('.', '')}", a.chunk)
                measure(mods, errs, todo, st, [swl], 11, f"cross{a.run}", a, extra=extra)
    print(f"[fv1 {a.stage}] done in {time.time() - t_start:.0f} s {time.strftime('%T')}", flush=True)


if __name__ == "__main__":
    main()
