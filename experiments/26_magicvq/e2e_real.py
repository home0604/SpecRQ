"""E7 magicvq v5: FULLY REAL end-to-end self-speculative decoding on TP=4 (GPUs 4-7), bf16 Llama-3.1-8B-Instruct.

Nothing is replayed or modeled:
  * real weights (paths.model = Llama-3.1-8B-Instruct), Megatron-style TP=4 shards per rank: 8 q-heads / 2 kv-heads,
    MLP 3584, lm_head vocab/4; vocab-parallel embedding (one extra small all_reduce per forward; frees 0.74 GiB / GPU
    that B16 x 32k needs); global greedy argmax by an int64 (value, -index) MAX all_reduce.
  * real prefill of the real prompts (per sequence, layer-wise: row-chunked GEMMs + one causal flash SDPA over the
    whole prompt), bf16 KV cache [L, 2, B, Hkv, T, D] (post-RoPE K).
  * real draft-cache construction from that cache (timed separately = "compression"):
      snapkv<W>   : SnapKV selection (last 32 prompt queries, softmax, pool 5, sum over the group; = tau_eval
                    snap_select) -> index list of W-32 positions per (layer, seq, kv-head); the draft reads those
                    positions + the window [P-32, qpos] straight from the target cache (no copy).
      vqpL2+r128  : 2-stage RQ (d8 K256, post-RoPE K, chnorm, calibrated pile-val codebooks 'p') encode of positions
                    [16, P); draft attention = VQ over [16, qpos-127] + bf16 sinks [0,16) + bf16 window
                    [qpos-127, qpos] from the target cache; per round the gamma+1 verified tokens are encoded.
      hyb512pL2   : SnapKV-512 set (sinks + top-480 per head) and window [P-32, qpos] bf16 from the target cache,
                    every other prompt token RQ2 (compacted per (layer, seq, kv-head) code planes); no per-round
                    encode (generated tokens stay in the bf16 window), = tau_eval 'hyb'.
  * real decode loop, CUDA graphs with device-side lengths: per round [gamma draft steps] -> [verify gamma+1] ->
    [greedy acceptance on device: accepted prefix, bonus token, per-sequence lengths advance by a+1 (ragged)] ->
    [RQ encode of the gamma+1 verified positions, RQ draft only] -> host reads a done flag (one sync per round).
    Draft rows' own K/V are written into the target cache at their positions (overwritten by the verify), so the
    window / in-round tokens are bf16 exactly as in tau_eval. Sequences that reached `gen` tokens are frozen (static
    batch: they still occupy their rows until the slowest sequence finishes).
    --accounting all_active (or both): MagicDec official accounting, measured: no row is frozen, the batch stops
    when the longest row has >= gen tokens, throughput = all tokens of all rows / decode wall (record key
    'all_active'); 'both' times static and all-active reps interleaved with shared plans / graphs / AR baseline.
  * AR baseline: same model code, same kernels (ragged Triton split-K flash-decoding, splits tuned the same way),
    CUDA graphs of 8 steps, no per-step host sync.
Timing: warm-up run excluded; `reps` timed runs (median, min, max); CUDA events per graph segment for the breakdown;
host = wall - GPU segments. Co-tenant check (nvidia-smi compute apps) recorded before and after every point.
Structure (restructure step 2b, 2026-12-03): this file is the DRIVER (CLI, records, opt-in experiment hooks). The model,
prefill, State, AR / spec loop and plan tuning live in specrq/specdec (attention-agnostic), every attention (target
full bf16, snapkv / stream, hyb, vqpL.., vqp..b128kvL1) in specrq/attn, built by name (specrq.attn.make). The opt-in
hooks receive the loop module specrq.specdec.loop as their `E` namespace. Old module names (Shard, forward, prefill,
State, run_ar, run_spec, tune_plan, Attn, Draft, CB, ...) are re-exported for importers; the loop / model globals
(RANK, WORLD, FI, forward, DRAFT_FWD, run_spec, tune_plan, Attn, ...) are forwarded both ways (_LIVE). Old subclasses
of the removed classes e2e_real.Draft / Attn (v15_e2e.py) no longer work.
Usage (4 ranks): torchrun --nproc_per_node 4 experiments/26_magicvq/e2e_real.py --task syn_quote --ctx 32768 --B 16 \
      --configs ar snapkv4096:3 vqpL2+r128:6 hyb512pL2:6 --tag v5
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
import types
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch  # noqa: E402
import torch.distributed as dist  # noqa: E402

import e2e_kern as EK  # noqa: E402  (alias of specrq.attn.kern; also hands it the opt-in kernel paths)
import specrq.attn as A  # noqa: E402
from specrq.attn import tune as AT  # noqa: E402
from specrq.attn.base import SINKS, WIN  # noqa: E402,F401
from specrq.attn.rq import RQCodebook as CB  # noqa: E402
from specrq.attn.select import snap_scores  # noqa: E402,F401
from specrq.nestkern.gpucheck import cotenants  # noqa: E402
from specrq import paths as SP  # noqa: E402  (configs/defaults.toml [paths])
from specrq.specdec import loop as L  # noqa: E402
from specrq.specdec import model as M  # noqa: E402
from specrq.specdec.loop import gmax_time  # noqa: E402
from specrq.specdec.model import (D, EOS, EPS, HID, HKVA, HQA, IMAX, INTER, NL, VOCAB, allreduce,  # noqa: E402,F401
                                  allreduce_max, embed, gargmax, layer_post, log, rms)

MODEL = SP.get("model")
OUTROOT = SP.get("outroot")
OUT = SP.get("e2e_real")
CBFILE = f"{SP.get('cb_dir')}/cb_d8K256x2_post_cn_greedy.pt"
HEADN = 32  # rep-mismatch fix: first HEADN cache positions of every (layer, k/v, seq, kv-head) are snapshotted after
#             prefill and compared after every config (an out-of-range append wraps into the next head's sinks)
make_draft = A.make  # draft backend from a config name; e2e_vqb.py wraps it (memory record)
Draft = A.make  # old name (e2e_real.Draft(name, m, st, cb))
# old module globals of e2e_real that now live in the loop / model / tuner: reading AND assigning them through this
# module acts on those (e.g. ER.WORLD = 1, ER.FI = .., ER.run_spec = wrapper, ER.tune_plan = .. as older tests do)
_LIVE = {**{k: M for k in ("RANK", "WORLD")}, **{k: AT for k in ("VQ_WAVE", "BF_WAVE")},
         **{k: L for k in ("forward", "DRAFT_FWD", "FI", "SOFT_REP", "LEGACY_T", "Shard", "State", "prefill", "capture",
                           "ev", "tune_plan", "Attn", "run_ar", "run_spec")}}


class _Compat(types.ModuleType):
    def __getattr__(self, name):
        if name in _LIVE:
            return getattr(_LIVE[name], name)
        raise AttributeError(name)

    def __setattr__(self, name, v):
        if name in _LIVE:
            setattr(_LIVE[name], name, v)
        else:
            super().__setattr__(name, v)


sys.modules[__name__].__class__ = _Compat


def nvsmi_apps():
    import subprocess
    idx = dict(r.split(", ")[::-1] for r in subprocess.run(["nvidia-smi", "--query-gpu=index,uuid",
                                                             "--format=csv,noheader"], capture_output=True,
                                                            text=True).stdout.strip().splitlines())
    rows = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory,gpu_uuid", "--format=csv,noheader"],
                          capture_output=True, text=True).stdout.strip().splitlines()
    gq = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.used,utilization.gpu", "--format=csv,noheader"],
                        capture_output=True, text=True).stdout.strip().splitlines()
    return {"time": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "apps": [{"pid": int(p), "mem": m, "gpu": idx.get(u.strip())} for p, m, u in
                     (x.split(", ") for x in rows if x.strip())],
            "gpus": [dict(zip(("index", "mem_used", "util"), r.split(", "))) for r in gq]}


def cocheck(own):
    """co-tenant record of GPUs 4-7 (this job's ranks excluded): apps + per-GPU memory / utilization."""
    n = nvsmi_apps()
    others = [x for x in n["apps"] if x["gpu"] in ("4", "5", "6", "7") and x["pid"] not in own]
    return {"cotenant": bool(others), "others": others, "nvsmi": n}


# ------------------------------------------------------------------------------------------------------------- main
def main():
    A.load_plugins()  # user backends: env SR_ATTN_MODULES / --attn_module FILE (specrq.attn; nothing set = no-op)
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True)
    ap.add_argument("--ctx", type=int, required=True)
    ap.add_argument("--B", type=int, required=True)
    ap.add_argument("--configs", nargs="+", required=True, help="ar | <draft>:<gamma>")
    ap.add_argument("--gen", type=int, default=256)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--skip", type=int, default=0, help="first prompt index")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--cbfile", default=CBFILE, help="v6: 'p'-format codebook file (e.g. a draft-trained one)")
    ap.add_argument("--cbx", nargs="*", default=[], metavar="TAG=PATH",
                    help="extra codebooks for per-draft use: config '<draft>@TAG:<gamma>' (e.g. vqpL2+r128@t2w:4) "
                         "uses PATH instead of --cbfile; same AR baseline / process")
    ap.add_argument("--accounting", default="static", choices=["static", "all_active", "both"],
                    help="batch accounting of the spec loop (both = interleaved reps in one run, shared graphs / AR)")
    ap.add_argument("--soft_rep_check", action="store_true",
                    help="v7: record (rep_out_differs) instead of aborting when a rep's spec output differs from rep 0")
    ap.add_argument("--lazy_max", action="store_true",
                    help="E10: lazy online max in the VQ LUT kernel (exact; same as MV_LUT_LAZY=1); default off")
    ap.add_argument("--legacy_T", action="store_true",
                    help="reproduce the pre-fix cache length T = ceil64(Pmax + gen + gmax + 2) (static-mode frozen rows "
                         "then write up to Pmax + gen + 2 gamma >= T at gamma 6 -> wrap into the next head's sinks)")
    ap.add_argument("--draft_w4", default=None, metavar="MARLIN_DIR",
                    help="v14: draft linears as Marlin INT4 shards from MARLIN_DIR (e2e_w4.py); verify stays bf16")
    ap.add_argument("--draft_fp16", action="store_true",
                    help="E7 fuse: INT4 draft with fp16 activations, no casts around Marlin (e2e_fuse.py; needs --draft_w4)")
    ap.add_argument("--fuse", action="store_true",
                    help="E7 fuse: Triton fused elementwise ops in the AR, verify and draft forwards (e2e_fuse.py)")
    ap.add_argument("--vq_wave_chunks", action="store_true",
                    help="E7/E10: tune_plan also tries VQ chunks whose grid fills 1 / 2 whole waves (kernel occupancy)")
    ap.add_argument("--vq_attn", default=None, metavar="mma[:k1=..,k2=..]",
                    help="E7/E10: VQ draft attention partials on the dequant + tensor-core kernel (36_vqattn_struct "
                         "vqmma; = MV_VQ_ATTN); needs the p3 contract (MV_LUT_VARIANT, set to auto if unset)")
    ap.add_argument("--bf16_attn", default=None, choices=["fi", "fi_force"],
                    help="E7 (opt-in): FlashInfer 0.2.0 (zero-copy, CUDA-graph mode, host re-plan per replay) for the M = 1 "
                         "bf16 attention: AR target step, SnapKV / StreamingLLM draft steps (experiments/39_fi_e2e); 'fi' = "
                         "a tune_plan candidate (used when faster incl. its per-step host plan cost), 'fi_force' = always")
    ap.add_argument("--bf16_wave_chunks", action="store_true",
                    help="E7 (opt-in): tune_plan also tries one / two-wave and wider bf16 split candidates")
    ap.add_argument("--verify_tile", default=None, choices=["fix"],
                    help="E7 (opt-in): target bf16 partials (verify) with two power-of-2 query-row blocks when that pads "
                         "less (gamma 8: 32 + 16 rows instead of 64; e2e_kern VERIFY_TILE)")
    ap.add_argument("--draft_stages", default=None, metavar="K",
                    help="E7 opt-in: Triton num_stages K of the bf16 partial kernel for launches WITH an index list (all "
                         "draft bf16 launches: SnapKV / hyb tokens, VQ sinks + window). e2e_kern BF_DRAFT_NUM_STAGES; "
                         "bit-equal output; default = 1 as before")
    ap.add_argument("--verify_stages", default=None, metavar="K[all]",
                    help="E7 (opt-in): Triton num_stages K for the bf16 partials without an index list with M >= 2 query "
                         "rows (target verify); 'Kall' = also M = 1 (target AR step). e2e_kern BF_NUM_STAGES; bit-equal "
                         "outputs (experiments/40_verify_h200)")
    a = ap.parse_args()
    if a.draft_stages:
        EK.BF_DRAFT_NUM_STAGES = int(a.draft_stages)
        assert 1 <= EK.BF_DRAFT_NUM_STAGES <= 8, a.draft_stages
    if a.verify_stages:
        EK.BF_NUM_STAGES = int(a.verify_stages.replace("all", ""))
        EK.BF_NUM_STAGES_MIN_M = 1 if a.verify_stages.endswith("all") else 2
        assert 1 <= EK.BF_NUM_STAGES <= 8, a.verify_stages
    if a.bf16_attn:
        sys.path.insert(0, str(REPO / "experiments" / "39_fi_e2e"))
        import fi_e2e
        L.FI = fi_e2e
        L.FI.MODE, L.FI.FP16_DRAFT = a.bf16_attn, bool(a.draft_fp16)
    AT.BF_WAVE = a.bf16_wave_chunks
    if a.verify_tile:
        EK.VERIFY_TILE = a.verify_tile
    if a.vq_wave_chunks:
        AT.VQ_WAVE = True
    if a.vq_attn:
        EK.VQ_ATTN = a.vq_attn
    if EK.VQ_ATTN and not EK.LUT_VARIANT:  # the vqmma kernel uses the p3 partial contract (_WS workspace, combine_ns)
        EK.LUT_VARIANT = "auto"
    if a.lazy_max:
        EK.LAZY_MAX = True
    L.SOFT_REP = a.soft_rep_check
    L.LEGACY_T = a.legacy_T
    torch.set_grad_enabled(False)
    dist.init_process_group("nccl")
    M.RANK, M.WORLD = dist.get_rank(), dist.get_world_size()
    RANK, WORLD = M.RANK, M.WORLD
    torch.cuda.set_device(RANK)
    lst = [None] * WORLD
    dist.all_gather_object(lst, os.getpid())
    own = set(lst)
    cot = lambda: [c for c in cotenants() if c[0] not in own]  # noqa: E731
    rec = {"args": vars(a), "world": WORLD, "nvsmi_apps_start": nvsmi_apps(), "cotenants_start": cot(),
           "co_start": cocheck(own)}
    rec["lut_lazy_max"] = EK.LAZY_MAX
    if A.PLUGINS:  # opt-in (key absent without plug-ins)
        rec["attn_plugins"] = A.plugin_info()
    rec["marlin_tile"] = os.environ.get("MV_MARLIN_TILE", "-1,-1")  # draft Marlin (thread_k, thread_n)
    rec["lut_variant"] = getattr(EK, "LUT_VARIANT", None)  # E10 p3: MV_LUT_VARIANT (None/"" = original kernel)
    if AT.VQ_WAVE or EK.VQ_ATTN:  # opt-in E7/E10 options (keys absent on the default path)
        rec["vq_wave_chunks"], rec["vq_attn"] = AT.VQ_WAVE, EK.VQ_ATTN
        if EK.VQ_ATTN:
            EK.mma_ext()  # build / load before any timing (rank 0 first)
    if L.FI is not None or AT.BF_WAVE or EK.VERIFY_TILE:  # opt-in E7 fast-path options (keys absent on the default path)
        rec["bf16_attn"], rec["bf16_wave_chunks"], rec["verify_tile"] = a.bf16_attn, AT.BF_WAVE, EK.VERIFY_TILE
        rec["verify_tile_nw"] = EK.VERIFY_TILE_NW
    if EK.BF_NUM_STAGES:  # opt-in (key absent on the default path)
        rec["verify_stages"] = a.verify_stages
    if EK.BF_DRAFT_NUM_STAGES:  # opt-in (key absent on the default path)
        rec["draft_stages"] = a.draft_stages
    log("co-tenants at start:", rec["cotenants_start"] or "none")
    prompts = json.load(open(f"{OUT}/prompts_{a.task}_ctx{a.ctx}.json"))[a.skip:a.skip + a.B]
    assert len(prompts) == a.B, len(prompts)
    t0 = time.time()
    m = L.Shard()
    torch.cuda.synchronize()
    log(f"weights loaded {time.time() - t0:.0f}s, alloc {torch.cuda.memory_allocated() / 2**30:.2f} GiB")
    rec["draft_w4"] = None
    if a.draft_w4:  # v14
        import e2e_w4
        w4 = e2e_w4.W4(a.draft_w4, RANK, WORLD, NL, D, HQA, HKVA, INTER)
        L.DRAFT_FWD = e2e_w4.make_forward(L, w4)
        rec["draft_w4"] = w4.info()
        torch.cuda.synchronize()
        log(f"draft INT4 (Marlin) loaded: {w4.gib:.2f} GiB/rank, alloc {torch.cuda.memory_allocated() / 2**30:.2f} GiB")
    if a.draft_fp16 or a.fuse:  # E7 fuse hook (both flags off: skipped, original code path)
        import e2e_fuse
        rec["fuse"] = e2e_fuse.install(L, m, a, w4 if a.draft_w4 else None)
    gammas = [int(c.split(":")[1]) for c in a.configs if c != "ar"]
    gmax = max(gammas + [1])
    P_list = [p["P"] for p in prompts]
    # rep-mismatch fix: in static accounting a row frozen at ngen <= gen + gamma keeps running draft + verify (writes
    # at length .. length + gamma) until the slowest row finishes -> max position P + gen + 2 gamma. The old bound
    # (gen + gmax + 2) let gamma >= 3 rows write past T into the next (seq, kv-head)'s first positions (attention
    # sinks / BOS) of the target cache, persisting for the rest of the process.
    T = -(-(max(P_list) + a.gen + (gmax if a.legacy_T else 2 * gmax) + 2) // 64) * 64
    st = L.State(m, a.B, T, a.gen, gmax)
    log(f"target cache T={T}: {st.tc.numel() * 2 / 2**30:.2f} GiB, free {torch.cuda.mem_get_info()[0] / 2**30:.2f} GiB")
    # ---- prefill
    qlast = [[None] * a.B for _ in range(NL)]
    g0 = torch.zeros(a.B, dtype=torch.int64, device="cuda")
    pf = []
    for b, p in enumerate(prompts):
        ids = torch.tensor(p["ids"], device="cuda")
        torch.cuda.synchronize()
        dist.barrier()
        t1 = time.perf_counter()
        g0[b] = L.prefill(m, st.tc, b, ids, qlast)
        torch.cuda.synchronize()
        pf.append(gmax_time(time.perf_counter() - t1))
        torch.cuda.empty_cache()
    st.set_prompts(P_list, g0)
    head0 = st.tc[:, :, :, :, :HEADN].clone()  # rep-mismatch fix: prompt-head integrity reference

    def head_changed():
        ch = (st.tc[:, :, :, :, :HEADN] != head0).any(-1)  # [L, 2, B, Hkv, HEADN]
        n = torch.tensor([int(ch.any(-1).sum())], device="cuda")
        dist.all_reduce(n)
        rows = ch.any(-1).any(-1).any(0).any(0).int()  # [B]
        dist.all_reduce(rows)
        pos = ch.any(0).any(0).any(0).any(0).int()
        dist.all_reduce(pos)
        return {"n_heads_changed": int(n.item()), "rows": [b for b, x in enumerate(rows.tolist()) if x],
                "positions": [p for p, x in enumerate(pos.tolist()) if x]}
    rec["prefill"] = {"total_s": sum(pf), "per_seq_s": pf, "P": P_list,
                      "peak_GiB": torch.cuda.max_memory_allocated() / 2**30}
    log(f"prefill {sum(pf):.1f}s (per seq {statistics.median(pf):.2f}s), peak {rec['prefill']['peak_GiB']:.2f} GiB")
    cb = CB(m, a.cbfile)
    rec["cbfile"] = a.cbfile
    cbs = {"": cb}
    rec["cbx"] = {}
    for x in a.cbx:
        tag, path = x.split("=", 1)
        cbs[tag] = CB(m, path)
        rec["cbx"][tag] = path
    rec["configs"] = {}
    ar_out = None
    for c in a.configs:
        torch.cuda.reset_peak_memory_stats()
        co_b = cocheck(own) if RANK == 0 else None
        tc0 = time.time()
        if c == "ar":
            r, out = L.run_ar(m, st, a.reps)
            ar_out = out
            r["out"] = out.tolist()
            rec["configs"]["ar"] = r
            r["co_before"], r["co_after"] = co_b, cocheck(own) if RANK == 0 else None
            r["prompt_head_after"] = head_changed()
            log(f"[ar] {statistics.median(x['tok_per_s'] for x in r['runs']):.1f} tok/s, step {r['step_ms']:.2f} ms")
        else:
            name, g = c.split(":")
            g = int(g)
            name, _, cbtag = name.partition("@")  # '<draft>@TAG': codebook from --cbx TAG=PATH
            d = make_draft(name, m, st, cbs[cbtag])
            ct = []
            for rep in range(4):  # compression: warm-up + 3 timed
                torch.cuda.synchronize()
                dist.barrier()
                t1 = time.perf_counter()
                d.build(st.tc, qlast)
                torch.cuda.synchronize()
                if rep:
                    ct.append(gmax_time(time.perf_counter() - t1))
            modes = ("static", "all_active") if a.accounting == "both" else (a.accounting,)
            r, out, lg = L.run_spec(m, st, d, g, a.reps, modes)
            r["compress_s"] = {"median": statistics.median(ct), "all": ct}
            r["out"] = out.tolist()  # static: gen tokens / row; all_active only: first gen slots (rows may be shorter)
            r["acc_log"] = lg.tolist()
            if "all_active" in r and ar_out is not None:  # greedy match vs AR on each row's overlapping prefix
                aa = r["all_active"]
                fd, mt = [], []
                for row, ao in zip(aa["out"], ar_out.tolist()):
                    n = min(len(row), len(ao))
                    dv = [i for i in range(n) if row[i] != ao[i]]
                    fd.append(dv[0] if dv else None)
                    mt.append(sum(int(row[i] == ao[i]) for i in range(n)) / max(1, n))
                aa["first_divergence_vs_ar"], aa["match_vs_ar_overlap"] = fd, mt
            r["peak_GiB"] = torch.cuda.max_memory_allocated() / 2**30
            rec["configs"][c] = r
            r["co_before"], r["co_after"] = co_b, cocheck(own) if RANK == 0 else None
            r["prompt_head_after"] = hc = head_changed()
            if hc["n_heads_changed"]:
                log(f"  WARNING prompt-head cache changed after {c}: {hc}")
            d.free()
            del d
            rr = r.get("runs") or r["all_active"]["runs"]
            if "all_active" in r:
                aa = r["all_active"]
                log(f"[{c}] all_active {statistics.median(x['tok_per_s'] for x in aa['runs']):.1f} tok/s, rounds "
                    f"{aa['runs'][0]['rounds']}, tokens {aa['total_tokens']}, tau {aa['tau']:.2f}")
            log(f"[{c}] {statistics.median(x['tok_per_s'] for x in rr):.1f} tok/s, rounds "
                f"{rr[0]['rounds']}, compress {statistics.median(ct):.2f}s, peak {r['peak_GiB']:.2f} GiB "
                f"({time.time() - tc0:.0f}s)")
        torch.cuda.empty_cache()
        if RANK == 0:
            os.makedirs(OUT, exist_ok=True)
            json.dump(rec, open(f"{OUT}/run_{a.tag}_{a.task}_ctx{a.ctx}_B{a.B}.json.partial", "w"))
    rec["g0"] = g0.tolist()
    rec["nvsmi_apps_end"] = nvsmi_apps()
    rec["cotenants_end"] = cot()
    rec["co_end"] = cocheck(own)
    rec["cotenant_any"] = bool(rec["co_start"]["cotenant"] or rec["co_end"]["cotenant"] or any(
        (x.get("co_before") or {}).get("cotenant") or (x.get("co_after") or {}).get("cotenant")
        for x in rec["configs"].values()))
    rec["wall_s"] = time.time() - t0
    rec["lut_variant_info"] = {str(k): v for k, v in getattr(EK, "LUT_VARIANT_INFO", {}).items()}
    if EK.VQ_ATTN:
        rec["vq_attn_info"] = {str(k): v for k, v in EK.VQ_ATTN_INFO.items()}
    if L.FI is not None:
        rec["fi_info"] = L.FI.info()
    if RANK == 0:
        json.dump(rec, open(f"{OUT}/run_{a.tag}_{a.task}_ctx{a.ctx}_B{a.B}.json", "w"))
    log("done", f"{time.time() - t0:.0f}s, co-tenants at end:", rec["cotenants_end"] or "none")
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
