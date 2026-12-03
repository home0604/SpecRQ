"""E7 magicvq step 1: greedy acceptance tau of compressed-KV self-speculative drafts on long PG-19 inputs.

Per prompt: bf16 prefill (SDPA), greedy AR generation of `gen` tokens with the bf16 target (bf16 KV), then one
teacher-forced pass over the generated region (layer by layer) that computes the target's verify-mode argmax and,
for every draft, G parallel "streams" (stream m = draft step m of a round, see specrq/tau/views.py round semantics).
tau(gamma) = tokens per round of the greedy round walk (accepted + 1). Draft definitions: specrq/tau/views.py.
Restructure step 2c (2026-12-03): the harness moved to specrq/tau (model / gen / tfpass / views / walk); this file is the
PG-19 / chat driver (same CLI, output) and keeps the old module API for its importers: M, rp, SNAP (module selection
state), snap_select, prefill_and_generate, tf_pass(f, ids_full, P, Kst, Vst, cs, specs, kvqs, G, metrics) (reads SNAP and
TIMES), walk, attend, kivi_fake. Scripts that re-executed the old tf_pass source (v12_w4.patch users v13 / v15_mix / v16 /
lutq_tau) run the frozen copy tau_eval_legacy.py.
Usage: python experiments/26_magicvq/tau_eval.py --ctx 8192 --n 8 --gen 256 --run v1
"""
import argparse
import json
import math
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mv_common import CB, EOS, POST, make_quant, SINKS, kv_tokens_equiv, MODEL, OUTROOT, KVQuant, attend, bits_of, build_prompts, draft_specs, kivi_fake, \
    load_books, rope  # noqa: E402,F401
from specrq import attn as SA  # noqa: E402  (plug-in backends: SA.load_plugins)
from specrq.tau import gen as TG  # noqa: E402
from specrq.tau import tfpass as TF  # noqa: E402
from specrq.tau import views as TV  # noqa: E402
from specrq.tau import walk as TW  # noqa: E402
from specrq.tau.model import M, rp  # noqa: E402,F401
from specrq.tau.walk import walk  # noqa: E402,F401

DEFAULT_DRAFTS = (["exact"] + [f"evict{b}" for b in (128, 256, 512, 1024, 2048, 4096)]
                  + [f"{v}{'' if r == 0 else f'+r{r}'}" for v in ("vqaL2", "vqaL1", "vqeL1") for r in (0, 64, 128, 256, 512)]
                  + ["vqeL2", "vqcL1", "kivi4", "kivi2", "kivi2+r128"])


TIMES = None  # optional {group key: seconds} profile of the draft groups in tf_pass (set to {} to enable)
SNAP = TG.new_snap()  # SnapKV selection state (MagicDec Engine/SnapKV defaults) of this module's API
# optional SNAP["p0"] (mt_tau.py multiturn): length of the prefill the selection was made at; the bf16 SnapKV window
# then starts at p0 - win (all tokens appended after that prefill stay bf16). Unset / None = current P (unchanged).


def snap_select(f, qr, kr, P):
    return TG.snap_select(f, qr, kr, P, SNAP)


def prefill_and_generate(f, ids, gen, Kst, Vst, cs):
    """ids [P] -> path (list of gen token ids); SnapKV selection into SNAP when SNAP["maxb"] > 0 (specrq.tau.gen)."""
    return TG.prefill_and_generate(f, ids, gen, Kst, Vst, cs, SNAP)


def tf_pass(f, ids_full, P, Kst, Vst, cs, specs, kvqs, G, metrics=False):
    """specrq.tau.tfpass.tf_pass over the views of specs / kvqs, with this module's SNAP and TIMES."""
    return TF.tf_pass(f, ids_full, P, Kst, Vst, cs, TV.views_for(specs, kvqs), G, metrics, snap=SNAP, times=TIMES)


@torch.no_grad()
def run_qual(a, f, tok, books, specs, kvqs, Kst, Vst, cs, out_path, t0):
    per = []
    for bi, b in enumerate(books[:a.n][: a.limit]):
        ids = torch.tensor([tok.bos_token_id] + b[: a.ctx - 1 + a.gen + 1], device="cuda")  # prompt ctx + gen + 1
        P = a.ctx
        prefill_and_generate(f, ids[:P], 0, Kst, Vst, cs)
        mets = tf_pass(f, ids, P, Kst, Vst, cs, specs, kvqs, 1, metrics=True)
        per.append({"idx": bi, "P": P, "metrics": mets})
        torch.cuda.empty_cache()
        print("qual", bi, P, f"{time.time() - t0:.0f}s", {n: (round(v["kl"] / v["n"], 3), round(v["top1"] / v["n"], 3))
                                                          for n, v in mets.items() if n != "target"}, flush=True)
    agg = {}
    for n in ["target"] + list(specs):
        tot = {k: sum(r["metrics"][n][k] for r in per) for k in per[0]["metrics"][n]}
        agg[n] = {"ppl": math.exp(tot["nll"] / tot["n"]), "n_tokens": tot["n"]}
        if n != "target":
            agg[n].update({"kl_target_draft": tot["kl"] / tot["n"], "tv": tot["tv"] / tot["n"],
                           "top1_agree": tot["top1"] / tot["n"]})
    res = {"config": {**vars(a), "specs": specs, "bits": {n: bits_of(s, kvqs) for n, s in specs.items()},
                      "kv_tokens_equiv": {n: kv_tokens_equiv(s, kvqs, a.ctx) for n, s in specs.items()}},
           "agg": agg, "per_prompt": per, "wall_s": time.time() - t0}
    json.dump(res, open(out_path, "w"), indent=1)
    for n, v in agg.items():
        print(n, json.dumps({k: round(x, 4) for k, x in v.items()}), flush=True)
    print("done", out_path, flush=True)


def main():
    SA.load_plugins()  # user backends (env SR_ATTN_MODULES / --attn_module FILE): their names resolve via reference_kv
    ap = argparse.ArgumentParser()
    ap.add_argument("--ctx", type=int, required=True)
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--gen", type=int, default=256)
    ap.add_argument("--G", type=int, default=8)
    ap.add_argument("--sets", nargs="+", default=["pg19", "chat"])
    ap.add_argument("--drafts", nargs="+", default=DEFAULT_DRAFTS)
    ap.add_argument("--gammas", type=int, nargs="+", default=[1, 2, 3, 4, 6, 8])
    ap.add_argument("--run", default="v1")
    ap.add_argument("--limit", type=int, default=None, help="debug: prompts per set")
    ap.add_argument("--dump_matches", action="store_true")
    ap.add_argument("--mode", choices=["tau", "qual"], default="tau",
                    help="qual: teacher-forced step-1 draft vs target on the TRUE book continuation (gen tokens after "
                         "the ctx-token PG-19 prompt): TV, KL(target||draft), top-1 agreement, PPL")
    a = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    t0 = time.time()
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL)
    books = load_books(tok, 2 * a.n, 8192 + 32768 + 1024)
    if a.mode == "qual":
        a.sets = ["pg19"]
        a.G = 1
    sets = build_prompts(tok, books, a.ctx, a.n, a.sets)
    print("prompts", {k: [len(x) for x in v] for k, v in sets.items()}, f"{time.time() - t0:.0f}s", flush=True)
    model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.bfloat16, local_files_only=True).cuda().eval()
    f = M(model)
    specs = TV.drop_full(draft_specs(a.drafts), a.ctx)
    SNAP["maxb"] = TV.snap_budget(specs)
    kvqs = TV.make_kvqs(specs, make_quant)
    maxT = max(len(x) for v in sets.values() for x in v) + a.gen + 8
    Kst = [torch.empty(maxT, f.Hkv, f.D, device="cuda", dtype=torch.bfloat16) for _ in range(f.nl)]
    Vst = [torch.empty(maxT, f.Hkv, f.D, device="cuda", dtype=torch.bfloat16) for _ in range(f.nl)]
    pos = torch.arange(maxT, device="cuda")
    cs = f.cos_sin(pos)
    out_dir = os.path.join(OUTROOT, "tau")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f"{a.mode}_{a.run}_ctx{a.ctx}.json")
    if a.mode == "qual":
        return run_qual(a, f, tok, books, specs, kvqs, Kst, Vst, cs, out_path, t0)
    res = {"config": {**vars(a), "specs": specs, "bits": {n: bits_of(s, kvqs) for n, s in specs.items()},
                      "kv_tokens_equiv": {n: kv_tokens_equiv(s, kvqs, a.ctx) for n, s in specs.items()},
                      "model": MODEL}, "per_prompt": []}
    if SA.PLUGINS:  # opt-in (key absent without plug-ins)
        res["config"]["attn_plugins"] = SA.plugin_info()
    for sname, prompts in sets.items():
        for pi, p in enumerate(prompts[: a.limit]):
            t1 = time.time()
            ids = p.cuda()
            P = ids.shape[0]
            path = prefill_and_generate(f, ids, a.gen, Kst, Vst, cs)
            t2 = time.time()
            full = torch.cat([ids, torch.tensor(path, device="cuda")])
            tgt, preds = tf_pass(f, full, P, Kst, Vst, cs, specs, kvqs, a.G)
            N = tgt.shape[0]
            pathn = torch.tensor(path[1:], device="cuda")
            rec = {"set": sname, "idx": pi, "P": P, "gen": len(path), "N": N,
                   "target_tf_vs_gen": (tgt == pathn).float().mean().item(), "drafts": {}}
            for n, pr in preds.items():
                rec["drafts"][n] = TW.draft_stats(pr, tgt, [g for g in a.gammas if g <= a.G], N, a.dump_matches)
            res["per_prompt"].append(rec)
            torch.cuda.empty_cache()
            print(sname, pi, P, len(path), f"gen {t2 - t1:.0f}s tf {time.time() - t2:.0f}s",
                  {n: (round(d["match_rate_step"][0], 3), round(d["g4"][0] / d["g4"][1], 2)) for n, d in
                   rec["drafts"].items()}, f"peak {torch.cuda.max_memory_allocated() / 2**30:.1f}GiB", flush=True)
            json.dump(res, open(out_path + ".partial", "w"))
    agg = TW.agg_sets(res["per_prompt"], sets, specs, a.gammas, a.G)
    res["agg"] = agg
    res["wall_s"] = time.time() - t0
    json.dump(res, open(out_path, "w"), indent=1)
    for sname, A in agg.items():
        print(sname, json.dumps({n: [round(v["alpha_step"][0], 3)] + [round(v[f"tau_g{g}"], 2) for g in a.gammas]
                                 for n, v in A["drafts"].items()}), flush=True)
    print("done", out_path, f"{time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
