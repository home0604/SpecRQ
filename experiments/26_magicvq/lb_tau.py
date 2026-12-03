"""E7 magicvq v4: greedy acceptance tau of compressed-KV drafts on LongBench / synthetic far-context workloads.

Same machinery as tau_eval.py (bf16 target, bf16 KV, target greedy trajectory, teacher-forced G-stream drafts, round
walk); only the prompts differ (lb_tasks.py). Candidates whose target output is shorter than --min_gen tokens are
skipped (logged) until --n samples are accepted. Resumable: completed samples in the .partial file are kept.
Restructure step 2c (2026-12-03): the harness is specrq/tau (gen / tfpass / views / walk / multiturn); this file is the
driver (same CLI, env, outputs). Draft names: specrq/tau/views.py (also e2e backend names, e.g. stream512 -> evict512).
The pre-2c copy that the tau_eval-patching scripts (v13 / v15_mix / v16 / lutq_tau) still run: lb_tau_legacy.py.
Usage: python experiments/26_magicvq/lb_tau.py --ctx 16384 --tasks gov_report syn_kv --n 20 --run v4a --drafts ...
"""
import argparse
import json
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mv_common import MODEL, OUTROOT, SINKS, bits_of, draft_specs, kv_tokens_equiv, make_quant  # noqa: E402,F401
from lb_tasks import LB_TASKS, SYN_TASKS, lb_prompts, load_haystack_books, syn_prompts  # noqa: E402
from specrq import attn as SA  # noqa: E402  (plug-in backends: SA.load_plugins)
from specrq import paths as SP  # noqa: E402  (repo root on sys.path via mv_common; configs/defaults.toml [paths])
from specrq.tau import gen as TG  # noqa: E402
from specrq.tau import tfpass as TF  # noqa: E402
from specrq.tau import views as TV  # noqa: E402
from specrq.tau import walk as TW  # noqa: E402
from specrq.tau.model import M  # noqa: E402


def main():
    SA.load_plugins()  # user backends (env SR_ATTN_MODULES / --attn_module FILE): their names resolve via reference_kv
    ap = argparse.ArgumentParser()
    ap.add_argument("--ctx", type=int, required=True)
    ap.add_argument("--tasks", nargs="+", default=LB_TASKS + SYN_TASKS)
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--n_cand", type=int, default=60)
    ap.add_argument("--gen", type=int, default=256)
    ap.add_argument("--min_gen", type=int, default=128)
    ap.add_argument("--G", type=int, default=6)
    ap.add_argument("--drafts", nargs="+", required=True)
    ap.add_argument("--run", default="v4")
    ap.add_argument("--min_frac", type=float, default=0.75)
    ap.add_argument("--skip_run", default=None, help="v4b: skip candidate ids already used or skipped in "
                    "tau_<skip_run>_<task>_ctx<ctx>.json (adds disjoint samples; --n counts the new ones)")
    ap.add_argument("--dump_matches", nargs="*", default=[], help="drafts whose per-position step-m match traces are "
                    "stored (for e2e_loop.py replay)")
    ap.add_argument("--only_run", default=None, help="v4b: evaluate only the ids of tau_<only_run>_<task>_ctx<ctx>.json "
                    "(e.g. a draft missing from that run, on the same samples)")
    ap.add_argument("--multiturn", default=None, help="opt-in multi-turn mode (mt_tau.py): SCBench-format prompt file "
                    "(path, or name -> <OUTROOT>/e2e_real/scbench/prompts_<name>_ctx<ctx>.json); --tasks is ignored")
    ap.add_argument("--mt_max_turns", type=int, default=None, help="multiturn: first k turns only (tests)")
    a = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    t0 = time.time()
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL)
    books = None
    model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.bfloat16, local_files_only=True).cuda().eval()
    f = M(model)
    specs = TV.drop_full(draft_specs(a.drafts), a.ctx)
    snap = TG.new_snap(TV.snap_budget(specs))
    kvqs = TV.make_kvqs(specs, make_quant)
    views = TV.views_for(specs, kvqs)
    maxT = a.ctx + a.gen + 8
    Kst = [torch.empty(maxT, f.Hkv, f.D, device="cuda", dtype=torch.bfloat16) for _ in range(f.nl)]
    Vst = [torch.empty(maxT, f.Hkv, f.D, device="cuda", dtype=torch.bfloat16) for _ in range(f.nl)]
    cs = f.cos_sin(torch.arange(maxT, device="cuda"))
    out_dir = SP.get("tau_lb")  # = <paths.outroot>/lb
    os.makedirs(out_dir, exist_ok=True)
    gammas = list(range(1, a.G + 1))
    if a.multiturn:
        import mt_tau
        return mt_tau.run(a, f, tok, specs, kvqs, Kst, Vst, cs, out_dir, t0, snap=snap)
    for task in a.tasks:
        out_path = os.path.join(out_dir, f"tau_{a.run}_{task}_ctx{a.ctx}.json")
        if os.path.exists(out_path):
            print("exists, skip", out_path, flush=True)
            continue
        res = {"config": {**vars(a), "task": task, "specs": specs, "bits": {n: bits_of(s, kvqs) for n, s in specs.items()},
                          "kv_tokens_equiv": {n: kv_tokens_equiv(s, kvqs, a.ctx) for n, s in specs.items()},
                          "model": MODEL}, "per_prompt": [], "skipped": []}
        if SA.PLUGINS:  # opt-in (key absent without plug-ins)
            res["config"]["attn_plugins"] = SA.plugin_info()
        if os.path.exists(out_path + ".partial"):
            old = json.load(open(out_path + ".partial"))
            if set(old["config"]["specs"]) == set(specs):
                res["per_prompt"], res["skipped"] = old["per_prompt"], old["skipped"]
        done = {r["id"] for r in res["per_prompt"]} | {r["id"] for r in res["skipped"]}
        only = None
        for flag, rn in (("skip", a.skip_run), ("only", a.only_run)):
            if rn:
                ref = json.load(open(os.path.join(out_dir, f"tau_{rn}_{task}_ctx{a.ctx}.json")))
                if flag == "skip":
                    done |= {r["id"] for r in ref["per_prompt"]} | {r["id"] for r in ref["skipped"]}
                else:
                    only = {r["id"]: r["text"] for r in ref["per_prompt"]}
        if task in SYN_TASKS:
            if books is None:
                books = load_haystack_books(tok)
            cands = syn_prompts(tok, task, a.ctx, a.n_cand, books)
        else:
            cands = lb_prompts(tok, task, a.ctx, a.n_cand, a.min_frac)
        print(task, "candidates", len(cands), "P", [len(c["ids"]) for c in cands[:8]], f"{time.time() - t0:.0f}s",
              flush=True)
        for c in cands:
            if len(res["per_prompt"]) >= a.n:
                break
            if c["id"] in done or (only is not None and c["id"] not in only):
                continue
            t1 = time.time()
            ids = torch.tensor(c["ids"], device="cuda")
            P = ids.shape[0]
            path = TG.prefill_and_generate(f, ids, a.gen, Kst, Vst, cs, snap)
            t2 = time.time()
            meta = {k: v for k, v in c.items() if k != "ids"}
            text = tok.decode(path, skip_special_tokens=True)
            if len(path) < a.min_gen + 1:
                res["skipped"].append({"id": c["id"], "P": P, "gen": len(path), "text": text[:400]})
                print(task, "skip", c["id"], P, len(path), flush=True)
                json.dump(res, open(out_path + ".partial", "w"))
                continue
            full = torch.cat([ids, torch.tensor(path, device="cuda")])
            times = {}
            tgt, preds = TF.tf_pass(f, full, P, Kst, Vst, cs, views, a.G, snap=snap, times=times)
            N = tgt.shape[0]
            pathn = torch.tensor(path[1:], device="cuda")
            if only is not None:
                meta["same_text_as_" + a.only_run] = text == only[c["id"]]
            rec = {"set": task, "id": c["id"], "P": P, "gen": len(path), "N": N, "meta": meta, "text": text,
                   "target_tf_vs_gen": (tgt == pathn).float().mean().item(), "group_s": times, "drafts": {}}
            for n, pr in preds.items():
                rec["drafts"][n] = TW.draft_stats(pr, tgt, gammas, N, n in a.dump_matches)
            res["per_prompt"].append(rec)
            torch.cuda.empty_cache()
            print(task, len(res["per_prompt"]), c["id"], P, len(path), f"gen {t2 - t1:.0f}s tf {time.time() - t2:.0f}s",
                  {n: round(d["g4"][0] / d["g4"][1], 2) for n, d in rec["drafts"].items()},
                  f"peak {torch.cuda.max_memory_allocated() / 2**30:.1f}GiB", {k: round(v) for k, v in times.items()},
                  flush=True)
            json.dump(res, open(out_path + ".partial", "w"))
        per = res["per_prompt"]
        agg = TW.agg_task(res, specs, gammas, a.G)
        res["agg"] = agg
        res["wall_s"] = time.time() - t0
        json.dump(res, open(out_path, "w"), indent=1)
        if per:
            print(task, "AGG", json.dumps({n: [round(v["alpha_step"][0], 3), round(v["tau_g3"], 2), round(v["tau_g6"], 2)]
                                            for n, v in agg["drafts"].items()}), flush=True)
    print("done", f"{time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
