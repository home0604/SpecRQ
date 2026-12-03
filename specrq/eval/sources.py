"""Measured-tau cells, draft names and KV formats for the E11 throughput model (specrq.eval).

Cells (teacher-forced greedy tau, H200, @w4 = INT4 Marlin draft weights; tau taken as independent of B [A1]):
  e44km    results/E7/vq_pos/tau_json/tau_e44km_e2e_<task>_ctx<ctx>.json (+ results/E11/h4_tau/raw/*_<task>_ctx<ctx>.json)
  e44bench results/E11/e44bench/tau.json [<task>_<ctx>]
  e44scb   results/E11/e44scb/raw/*_ctx131072.json (agg turns_ge2 / turn1), or an explicit json
Cell id: '<set>:<task>:<ctx>[:<part>]'.
"""
import glob
import json
import math
import os
import re
import statistics

from .model import L4_NAME, R, RR, REPO as REPO_ROOT

TJ = RR("E7", "vq_pos", "tau_json")
H4 = RR("E11", "h4_tau", "raw")
E44BENCH = RR("E11", "e44bench", "tau.json")
E44SCB = RR("E11", "e44scb", "raw")
E44KM_TASKS = {131072: ["syn_quote", "pg19", "ruler_niah_multikey_3", "ruler_qa_1", "ruler_cwe"],
               32768: ["syn_quote", "ruler_niah_multikey_3"]}
BENCH_LABELS = [("inf_ensum_131072", "InfBench En.Sum 128k"), ("lbcite_govreport_32768", "LB-Cite gov_report 32k"),
                ("lbcite_chat_32768", "LB-Cite chat 32k"), ("inf_kv_131072", "InfBench Retr.KV 128k"),
                ("inf_enqa_131072", "InfBench En.QA 128k")]
SCB_NAMES = {"kv": "Retr.KV", "vt": "Retr.VT", "prefix_suffix": "Retr.PrefixSuffix", "qa_eng": "En.QA",
             "summary_with_needles": "Sum+NIAH", "choice_eng": "En.MC", "summary": "En.Sum"}

# ------------------------------------------------------------------ KV formats
# template id -> (d, stage sizes); code bits per element = sum(log2 K) / d
TEMPLATES = {"p0": (8, [256]), "p1": (8, [1024]), "p2": (8, [4096]), "p6": (4, [64]), "p7": (8, [256, 16]),
             "p11": (8, [256, 64]), "p13": (4, [128]), "p12": (4, [256]), "r2": (8, [256, 256]), "p15": (4, [512]),
             "p14": (4, [1024]), "p16": (4, [256, 16]), "r3": (8, [256, 256, 256])}
H_KV, HEAD_DIM, BLOCK_N = 8, 128, 128
SNAP_BUDGET = 4096
SINKS = 16  # exact attention sinks of the VQ draft (e2e_vqb SINKS)
SNAP_IDX_PER_HEAD = 4065  # int32 entries per (layer, kv head): e2e_vqb draft_theory idx_GiB at 32k B1 (gov_e2e_h200_v2) [V]


def bits(tpl):
    d, ks = TEMPLATES[tpl]
    return sum(math.log2(k) for k in ks) / d


H4_KNOWN = re.compile(r"h4o[1-6]")  # trained d4 K256 1-stage codebooks O1..O6 (results/E11/h4_tau/README.md)
MEASURED_N, MEASURED_R = BLOCK_N, 128  # block size / recent window of every measured kernel and batch-grid step


def parse_draft(key):
    """draft key (tau json / e2e config, with or without '@w4' / ':g') -> dict(kind, tag, ...).
    vq: k_tpl, v_tpl (None when the tag names no known template; 'why' says why), share, N (block size), S (stages used,
    kvL<S>), R (recent window). snapkv: budget. Anything else: kind 'other'."""
    k = key.split("@")[0].split(":")[0]
    if k.startswith("snapkv"):
        return dict(kind="snapkv", budget=int(k[len("snapkv"):]), tag=k)
    m = re.fullmatch(r"vqp(?P<tag>.+?)b(?P<N>\d+)kvL(?P<S>\d)\+r(?P<R>\d+)", k)
    if not m:
        return dict(kind="other", tag=k, why=f"{k}: not a vqp<tag>b<N>kvL<S>+r<R> / snapkv<budget> key")
    tag = m["tag"]
    t = tag[3:] if tag.startswith("km_") else tag
    why = None
    if t.startswith("h4"):  # trained d4 K256 1 stage, only the known objectives
        kt = vt = "p12" if H4_KNOWN.fullmatch(t) else None
        why = None if kt else f"unknown h4 tag {t!r} (known: h4o1..h4o6 = d4 K256 1 stage)"
    elif t.startswith("pc_p12"):  # post-corrected d4 K256 1 stage
        kt = vt = "p12"
    elif re.fullmatch(r"k(p\d+)v(p\d+)(ax)?", t):
        kt, vt = re.fullmatch(r"k(p\d+)v(p\d+)(ax)?", t).groups()[:2]
    else:
        kt = vt = re.sub(r"(sh|g\d+)?(ax)?$", "", t)
    sm = re.search(r"(sh|g(\d+))(ax)?$", t)
    share = (H_KV if sm[1] == "sh" else int(sm[2])) if sm else 1  # kv heads per table
    if kt not in TEMPLATES or vt not in TEMPLATES:
        why = why or f"tag {t!r} names no template in sources.TEMPLATES"
        kt = vt = None
    return dict(kind="vq", tag=tag, k_tpl=kt, v_tpl=vt, share=share, N=int(m["N"]), S=int(m["S"]), R=int(m["R"]),
                **({"why": why} if why else {}))


def kernel_issue(p):
    """None if a measured Level 4 kernel can stand for this VQ draft, else the reason (-> 'kernel missing').
    Measured kernels: K = V template, unshared tables, block mean N 128, all stages of the template used."""
    if p.get("kind") != "vq":
        return f"draft kind {p.get('kind')}"
    if p.get("k_tpl") is None:
        return p.get("why", "template not parsed")
    if p["k_tpl"] != p["v_tpl"]:
        return f"K/V split {p['k_tpl']}/{p['v_tpl']}"
    if p.get("share", 1) != 1:
        return f"shared tables ({p['share']} kv heads per table)"
    if p.get("N", BLOCK_N) != MEASURED_N:
        return f"block size N {p['N']} (kernels measured at N {MEASURED_N})"
    ns = len(TEMPLATES[p["k_tpl"]][1])
    if p.get("S", ns) != ns:
        return f"L{p['S']} of {p['k_tpl']} ({ns} stages; kernels measured with all stages)"
    if p["k_tpl"] not in L4_NAME:
        return f"no Level 4 kernel for template {p['k_tpl']}"
    return None


def step_issue(p):
    """None if the batch-grid step constants (REST / WIN / snap_step) apply to this draft, else the reason."""
    if p.get("kind") == "snapkv" and p.get("budget") != SNAP_BUDGET:
        return f"snapkv budget {p.get('budget')} (batch grid measured snapkv{SNAP_BUDGET} only)"
    if p.get("kind") == "vq" and p.get("R", MEASURED_R) != MEASURED_R:
        return f"recent window R {p['R']} (batch grid WIN measured at r{MEASURED_R})"
    return None


def l4_name(p):
    """Level 4 kernel name of a parsed VQ draft, None unless kernel_issue(p) is None"""
    return None if kernel_issue(p) else L4_NAME.get(p["k_tpl"])


def alloc_tokens(P, gen, gmax):
    """e2e allocation (experiments/26_magicvq/e2e_real.py + e2e_vqb.py): target cache T = ceil64(P + gen + 2 gmax + 2);
    draft code / block-mean planes Tc = ceil128(T). Returns (T, Tc)."""
    T = -(-(P + gen + 2 * gmax + 2) // 64) * 64
    return T, -(-T // BLOCK_N) * BLOCK_N


def hbm_known(p):
    return p.get("kind") == "snapkv" or (p.get("kind") == "vq" and p.get("k_tpl") is not None
                                         and p.get("S", 1) <= len(TEMPLATES[p["k_tpl"]][1]))


def hbm_bytes(p, P, gen, gmax, B, layers=32, model_state=True):
    """KV bytes in HBM for prompt length P, generation length gen and max gamma gmax, with the e2e allocation
    (alloc_tokens): target bf16 KV over T tokens + draft-side state over Tc tokens (x B), per SUMMARY.md §3.4 (b) and
    e2e_vqb.py draft_theory. Returns {target_kv, draft_codes, block_mean, codebooks, sink_state, snap_idx, total} in
    bytes (sink_state: int32 sink indices / counts / lo + 5 per-row cursors, as draft_theory sink_idx + state).
    Draft fields and total are None when the draft is not parsed (kind other, unknown template)."""
    T, Tc = alloc_tokens(P, gen, gmax)
    el = layers * 2 * H_KV * HEAD_DIM  # K + V elements per token
    out = dict(target_kv=B * T * el * 2, draft_codes=0, block_mean=0, codebooks=0, sink_state=0, snap_idx=0)
    if not hbm_known(p):
        return dict(out, draft_codes=None, block_mean=None, codebooks=None, sink_state=None, snap_idx=None, total=None)
    if p["kind"] == "vq":
        S = {t: TEMPLATES[t][1][:p.get("S", len(TEMPLATES[t][1]))] for t in (p["k_tpl"], p["v_tpl"])}
        bk, bv = (sum(math.log2(k) for k in S[t]) / TEMPLATES[t][0] for t in (p["k_tpl"], p["v_tpl"]))
        out["draft_codes"] = int(B * Tc * layers * H_KV * HEAD_DIM * (bk + bv) / 8)
        out["block_mean"] = B * (Tc // p.get("N", BLOCK_N)) * el * 2
        tab = sum(layers * (H_KV // p.get("share", 1)) * (sum(S[t]) * TEMPLATES[t][0])
                  for t in (p["k_tpl"], p["v_tpl"]))
        # fp16 tables + fp32 encode copy + fp32 per-(layer, side, head, channel) sd and mu/sd
        out["codebooks"] = tab * 2 + tab * 4 + 2 * el * 4
        if model_state:  # once per model (the per-layer sum passes it for layer 0 only)
            out["sink_state"] = (B * H_KV * SINKS + B * H_KV + B + 5 * B) * 4
    else:
        out["snap_idx"] = B * layers * H_KV * SNAP_IDX_PER_HEAD * 4
    out["total"] = sum(out.values())
    return out


# ------------------------------------------------------------------ measured per-round encode (e2e raw jsons)
E2E_RUN_RE = re.compile(r"run_(?P<prefix>[^_]+)_b(?P<B>\d+)_g(?P<gen>\d+)(?:_r(?P<rep>\d+))?_(?P<task>.+)_ctx(?P<ctx>\d+)"
                        r"_B\d+\.json$")
# CUDA VQ encoder runs only (gov_e2e_h200 v1 used the old encoder: 0.18-2.6 ms per round)
TENC_DIRS = [RR("E11", "gov_e2e_h200_v2", "raw")]


def measured_tenc(dirs=None):
    """{(ctx, B): dict(ms, n, min, max, src)}: median over every VQ config / gamma / gen / timed rep of
    all_active encode_s / rounds x 1000 in the raw e2e jsons of dirs (default TENC_DIRS)"""
    vals = {}
    for d in dirs or TENC_DIRS:
        for f in sorted(glob.glob(os.path.join(d, "run_*.json"))):
            m = E2E_RUN_RE.search(os.path.basename(f))
            if not m:
                continue
            for c, v in json.load(open(f))["configs"].items():
                if c == "ar" or parse_draft(c)["kind"] != "vq" or "all_active" not in v:
                    continue
                for x in v["all_active"]["runs"]:
                    if "encode_s" in x and x.get("rounds"):
                        vals.setdefault((int(m["ctx"]), int(m["B"])), []).append(x["encode_s"] / x["rounds"] * 1e3)
    src = ", ".join(os.path.relpath(d, REPO_ROOT) if d.startswith(REPO_ROOT) else d for d in (dirs or TENC_DIRS))
    return {k: dict(ms=statistics.median(v), n=len(v), min=min(v), max=max(v), src=src) for k, v in vals.items()}


# ------------------------------------------------------------------ tau cells
def e44km_drafts(task, ctx, h4=True):
    """drafts of an e44km cell, updated with the e44h4 raw files of the same (task, ctx) (duplicate keys are equal)"""
    D = json.load(open(f"{TJ}/tau_e44km_e2e_{task}_ctx{ctx}.json"))["agg"]["drafts"]
    if h4:
        for f in sorted(os.listdir(H4)):
            if f.endswith(f"_{task}_ctx{ctx}.json"):
                D.update(json.load(open(os.path.join(H4, f)))["agg"]["drafts"])
    return D


def tau_src(cell_id):
    s = cell_id.split(":")
    if s[0] == "e44km":
        return f"results/E7/vq_pos/tau_json/tau_e44km_e2e_{s[1]}_ctx{s[2]}.json + results/E11/h4_tau/raw/*_{s[1]}_ctx{s[2]}.json"
    if s[0] == "e44bench":
        return f"results/E11/e44bench/tau.json[{s[1]}_{s[2]}]"
    if s[0] == "e44scb":
        return f"results/E11/e44scb/raw/*_mt_scb_{s[1]}_ctx{s[2]}.json agg.{s[3]}"
    return cell_id


def speedup_ar_cells(scb_json=None, turn1=False):
    """[(group, label, ctx, drafts, cell_id)] in the order of experiments/53_template_select/speedup_ar.py"""
    cells = []
    for ctx in (32768, 131072):
        cells.append(("synthetic", f"syn_quote {ctx // 1024}k", ctx, e44km_drafts("syn_quote", ctx),
                      f"e44km:syn_quote:{ctx}"))
    E = json.load(open(E44BENCH))
    for key, lab in BENCH_LABELS:
        t, c = key.rsplit("_", 1)
        cells.append(("public, single query", lab, E[key]["ctx"], E[key]["drafts"], f"e44bench:{t}:{c}"))
    paths = sorted(glob.glob(os.path.join(E44SCB, "*_ctx131072.json"))) or ([scb_json] if scb_json else [])
    for p in paths:
        S = json.load(open(p))["agg"]
        t = os.path.basename(p).split("_mt_scb_")[1].rsplit("_ctx", 1)[0]
        for part, suf in [("turns_ge2", "turns ≥ 2")] + ([("turn1", "turn 1")] if turn1 else []):
            cells.append(("SCBench multi-turn", f"SCBench {SCB_NAMES.get(t, t)} 128k, {suf}", 131072,
                          S[part]["drafts"] if "drafts" in S[part] else S[part], f"e44scb:{t}:131072:{part}"))
    return cells


def load_cell(cell_id):
    """(group, label, ctx, drafts) of one cell id"""
    s = cell_id.split(":")
    if s[0] == "e44km":
        ctx = int(s[2])
        return "e44km", f"{s[1]} {ctx // 1024}k", ctx, e44km_drafts(s[1], ctx)
    if s[0] == "e44bench":
        E = json.load(open(E44BENCH))
        key = f"{s[1]}_{s[2]}"
        lab = dict(BENCH_LABELS).get(key, f"{s[1]} {int(s[2]) // 1024}k")
        return "public, single query", lab, E[key]["ctx"], E[key]["drafts"]
    if s[0] == "e44scb":
        p = glob.glob(os.path.join(E44SCB, f"*_mt_scb_{s[1]}_ctx{s[2]}.json"))
        if not p:
            raise FileNotFoundError(f"no e44scb raw json for {cell_id}")
        S = json.load(open(p[0]))["agg"][s[3]]
        return "SCBench multi-turn", f"SCBench {SCB_NAMES.get(s[1], s[1])} {int(s[2]) // 1024}k, {s[3]}", int(s[2]), \
            S["drafts"] if "drafts" in S else S
    raise ValueError(f"unknown cell id {cell_id!r} (e44km:<task>:<ctx> | e44bench:<task>:<ctx> | e44scb:<task>:<ctx>:<part>)")


def e44km_cell_ids():
    return [f"e44km:{t}:{c}" for c, ts in E44KM_TASKS.items() for t in ts]
