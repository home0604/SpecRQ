"""E11 multi-turn (shared-context) greedy tau (moved from experiments/26_magicvq/mt_tau.py run, restructure step 2c; the
driver is still lb_tau.py --multiturn <prompt file>, mt_tau.py keeps run() with the old signature).

Semantics (SCBench multi-turn mode, KV reuse):
  * turn 1: prefill of prefix_ids + turns[0].q_ids (shared context + query 1) with gen.prefill_and_generate, exactly as
    the single-prompt mode (SnapKV selection made here, once); target greedy generation until an end token or --gen
    tokens; teacher-forced tf_pass over that turn's generated tokens (tau per draft).
  * turn i >= 2: the follow-up ids (official: <ground-truth answer of turn i-1><|eot_id|> + user header + query i +
    assistant header) are appended to the KV of the previous PROMPT (the model's own answer of turn i-1 is dropped, as
    SCBench's GreedySearch keeps decode KV in a temporary cache in golden-context mode). The follow-up is prefilled
    on top of the cached target KV (fp32 attention, gen.extend_and_generate), then greedy decode, then tf_pass with
    P = the turn's prompt length.
  * what each draft keeps for turns >= 2 (all read the target's bf16-weight KV of the prompt in their own format):
      target / exact : everything bf16.
      snapkv<B>      : the per-(layer, kv-head) set selected ONCE at the turn-1 prefill (B - 32 tokens from
                       [0, P1 - 32)) + every token from P1 - 32 on in bf16 (the turn-1 observation window, all
                       follow-ups, the current turn's in-round tokens); snap["p0"] = P1. This matches the official
                       SCBench SnapKV cache (minference/modules/kvcompression.py BaseKVCache.update: compress at the first
                       prefill, append later tokens uncompressed).
      hyb            : same SnapKV set / window with p0 = P1; the rest VQ.
      evict<B>       : StreamingLLM as in the single-prompt harness: 16 sinks + the last B - 16 positions before each
                       query (sliding window). NOT the official SCBench StreamingLLM cache (n_init 128 + n_local 3968
                       of the first prefill, then everything appended).
      vq / kivi      : every non-sink position encoded (follow-up tokens are encoded like generated tokens are in the
                       single-prompt mode: fake-quant of the whole [0, Tt) context each tf_pass; +r<R>: the last R
                       positions before each query bf16). Block-mean formats recompute the means of blocks that a
                       follow-up extends (a real cache would freeze them; same caveat as for generated tokens).
  * turns whose target output is shorter than --min_gen + 1 tokens get no tau (recorded, conversation continues).
Target correctness per turn: scorer.official_pred / scorer.score / scorer.NAME (experiments/63_scbench/scb_score.py, passed
in by the driver) plus ref_in_pred (reference string containment, all list items) for every turn.
Output: <out_dir>/tau_<run>_mt_<file stem>.json; agg per turn index, over turns >= 2 (the key number) and all.
"""
from __future__ import annotations

import json
import os
import time

import torch

from . import gen as TG
from . import tfpass as TF
from . import views as TV
from . import walk as TW
from .model import EOS


def ref_in_pred(pred, ref):
    refs = ref if isinstance(ref, list) else [ref]
    return all(str(r) in pred for r in refs)


def run(a, f, tok, specs, kvqs, Kst, Vst, cs, out_dir, t0, *, snap, scorer, model, prompt_root):
    """a: lb_tau args (multiturn, ctx, n, gen, min_gen, G, run, dump_matches, mt_max_turns). prompt_root: the dir of
    named prompt files (<prompt_root>/prompts_<name>_ctx<ctx>.json)."""
    path_in = a.multiturn
    if not os.path.exists(path_in):
        path_in = os.path.join(prompt_root, f"prompts_{a.multiturn}_ctx{a.ctx}.json")
    stem = os.path.basename(path_in)[len("prompts_"):-len(".json")]
    recs = json.load(open(path_in))
    out_path = os.path.join(out_dir, f"tau_{a.run}_mt_{stem}.json")
    if os.path.exists(out_path):
        print("exists, skip", out_path, flush=True)
        return
    gammas = list(range(1, a.G + 1))
    maxT = Kst[0].shape[0]
    views = TV.views_for(specs, kvqs)
    res = {"config": {**vars(a), "prompt_file": path_in, "specs": specs, "model": model,
                      "semantics": "SCBench multi-turn golden context; SnapKV selected once at the turn-1 prefill "
                                   "(SNAP p0 = P1), later tokens bf16; evict sliding; vq / kivi encode all; see mt_tau.py"},
           "per_prompt": []}
    if os.path.exists(out_path + ".partial"):
        old = json.load(open(out_path + ".partial"))
        if set(old["config"]["specs"]) == set(specs):
            res["per_prompt"] = old["per_prompt"]
    done = {r["id"] for r in res["per_prompt"]}
    print("multiturn", path_in, "samples", len(recs), "turns", [r["n_turns"] for r in recs], f"{time.time() - t0:.0f}s",
          flush=True)
    for c in recs[: a.n]:
        if c["id"] in done:
            continue
        turns = c["turns"][: a.mt_max_turns] if a.mt_max_turns else c["turns"]
        cur = list(c["prefix_ids"]) + list(turns[0]["q_ids"])
        assert len(c["prefix_ids"]) + sum(len(t["q_ids"]) for t in turns) + a.gen + 1 <= maxT, (c["id"], maxT)
        snap["p0"] = None
        trec = []
        for ti, turn in enumerate(turns):
            t1 = time.time()
            if ti == 0:
                path = TG.prefill_and_generate(f, torch.tensor(cur, device="cuda"), a.gen, Kst, Vst, cs, snap)
                snap["p0"] = len(cur)  # == P for turn 1 (tf_pass unchanged); fixes the SnapKV window start later
            else:
                p0 = len(cur)
                cur += list(turn["q_ids"])
                path = TG.extend_and_generate(f, turn["q_ids"], p0, a.gen, Kst, Vst, cs)
            P = len(cur)
            t2 = time.time()
            pred, npred = scorer.official_pred(tok, path, turn["max_new"], EOS)
            r = {"turn": ti, "subtask": turn["subtask"], "P": P, "q_len": len(turn["q_ids"]), "gen": len(path),
                 "ended_eos": bool(path) and path[-1] in EOS, "text": tok.decode(path, skip_special_tokens=True),
                 "pred_official": pred, "official_max_new": turn["max_new"],
                 "pred_cut_by_gen": not (path and path[-1] in EOS) and len(path) < turn["max_new"],
                 "score": scorer.score(turn["subtask"], pred, turn["ref"]), "scorer": scorer.NAME.get(turn["subtask"]),
                 "ref_in_pred": ref_in_pred(pred, turn["ref"]), "answer_in_prompt": turn.get("answer_in_prompt")}
            if len(path) < a.min_gen + 1:
                r["skipped"] = True
                trec.append(r)
                print(c["id"], "turn", ti, "skip (gen", len(path), ")", flush=True)
                continue
            full = torch.tensor(cur + path, device="cuda")
            times = {}
            tgt, preds = TF.tf_pass(f, full, P, Kst, Vst, cs, views, a.G, snap=snap, times=times)
            N = tgt.shape[0]
            r.update(N=N, target_tf_vs_gen=(tgt == torch.tensor(path[1:], device="cuda")).float().mean().item(),
                     group_s=times, gen_s=t2 - t1, tf_s=time.time() - t2, drafts={})
            for n, pr in preds.items():
                r["drafts"][n] = TW.draft_stats(pr, tgt, gammas, N, n in a.dump_matches, f32=True)
            trec.append(r)
            torch.cuda.empty_cache()
            print(c["id"], "turn", ti, "P", P, "gen", len(path), f"gen {t2 - t1:.0f}s tf {time.time() - t2:.0f}s",
                  "score", r["score"], {n: round(d[f"g{a.G}"][0] / d[f"g{a.G}"][1], 2) for n, d in r["drafts"].items()},
                  f"peak {torch.cuda.max_memory_allocated() / 2**30:.1f}GiB", flush=True)
        snap["p0"] = None
        res["per_prompt"].append({"id": c["id"], "task": c["task"], "P1": len(c["prefix_ids"]) + len(turns[0]["q_ids"]),
                                  "P_final": len(cur), "n_turns": len(turns), "turns": trec})
        json.dump(res, open(out_path + ".partial", "w"))
    per = res["per_prompt"]
    allt = [t for p in per for t in p["turns"]]
    nt = max((p["n_turns"] for p in per), default=0)
    res["agg"] = {"n_prompts": len(per), "n_turns_skipped": sum(bool(t.get("skipped")) for t in allt),
                  "turns_ge2": TW.agg_turns([t for t in allt if t["turn"] >= 1], specs, gammas, a.G),
                  "turn1": TW.agg_turns([t for t in allt if t["turn"] == 0], specs, gammas, a.G),
                  "all": TW.agg_turns(allt, specs, gammas, a.G),
                  "per_turn": {str(i + 1): TW.agg_turns([t for t in allt if t["turn"] == i], specs, gammas, a.G)
                               for i in range(nt)}}
    res["wall_s"] = time.time() - t0
    json.dump(res, open(out_path, "w"), indent=1)
    A = res["agg"]["turns_ge2"].get("drafts", {})
    print("AGG turns>=2", json.dumps({n: round(v[f"tau_g{a.G}"], 2) for n, v in A.items()}), "turn1",
          json.dumps({n: round(v[f"tau_g{a.G}"], 2) for n, v in res["agg"]["turn1"].get("drafts", {}).items()}), flush=True)
    print("done", out_path, f"{time.time() - t0:.0f}s", flush=True)
