"""E11 multi-turn (shared-context) greedy tau: lb_tau.py --multiturn <prompt file> (opt-in; lb_tau's default path is
unchanged). Prompt files: experiments/63_scbench/make_scbench_prompts.py (SCBench multi-turn, golden context).

Semantics (SCBench multi-turn mode, KV reuse):
  * turn 1: prefill of prefix_ids + turns[0].q_ids (shared context + query 1) with tau_eval.prefill_and_generate,
    exactly as the single-prompt mode (SnapKV selection made here, once); target greedy generation until an end token
    or --gen tokens; teacher-forced tf_pass over that turn's generated tokens (tau per draft).
  * turn i >= 2: the follow-up ids (official: <ground-truth answer of turn i-1><|eot_id|> + user header + query i +
    assistant header) are appended to the KV of the previous PROMPT (the model's own answer of turn i-1 is dropped, as
    SCBench's GreedySearch keeps decode KV in a temporary cache in golden-context mode). The follow-up is prefilled
    on top of the cached target KV (fp32 attention, mv_common.attend, as the target part of tf_pass), then greedy
    decode, then tf_pass with P = the turn's prompt length.
  * what each draft keeps for turns >= 2 (all read the target's bf16-weight KV of the prompt in their own format):
      target / exact : everything bf16.
      snapkv<B>      : the per-(layer, kv-head) set selected ONCE at the turn-1 prefill (B - 32 tokens from
                       [0, P1 - 32)) + every token from P1 - 32 on in bf16 (the turn-1 observation window, all
                       follow-ups, the current turn's in-round tokens); SNAP["p0"] = P1 in tf_pass. This matches the
                       official SCBench SnapKV cache (minference/modules/kvcompression.py BaseKVCache.update: compress
                       at the first prefill, append later tokens uncompressed).
      hyb            : same SnapKV set / window with p0 = P1; the rest VQ.
      evict<B>       : StreamingLLM as in the single-prompt harness: 16 sinks + the last B - 16 positions before each
                       query (sliding window). NOT the official SCBench StreamingLLM cache (n_init 128 + n_local 3968
                       of the first prefill, then everything appended).
      vq / kivi      : every non-sink position encoded (follow-up tokens are encoded like generated tokens are in the
                       single-prompt mode: fake-quant of the whole [0, Tt) context each tf_pass; +r<R>: the last R
                       positions before each query bf16). Block-mean formats recompute the means of blocks that a
                       follow-up extends (a real cache would freeze them; same caveat as for generated tokens).
  * turns whose target output is shorter than --min_gen + 1 tokens get no tau (recorded, conversation continues).
Target correctness per turn: experiments/63_scbench/scb_score.py (official scorer where it is pure python; summary /
repoqa: None) on the official prediction (first official max_new tokens, end token excluded), plus ref_in_pred
(reference string containment, all list items) for every turn.
Output: <OUTROOT>/lb/tau_<run>_mt_<file stem>.json; agg per turn index, over turns >= 2 (the key number) and all.
"""
import json
import math
import os
import sys
import time

import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "63_scbench"))
import tau_eval as TE  # noqa: E402
from mv_common import EOS, MODEL, OUTROOT, attend  # noqa: E402
import scb_score  # noqa: E402


@torch.no_grad()
def extend_and_generate(f, new_ids, p0, gen, Kst, Vst, cs):
    """Append new_ids at positions p0 .. p0+n-1 on top of the cached target KV Kst/Vst[:p0] (target bf16 weights;
    attention in fp32 as tf_pass's target), then greedy AR decode of up to gen tokens (decode loop = copy of
    tau_eval.prefill_and_generate's). Returns path."""
    n = len(new_ids)
    P = p0 + n
    cos, sin = cs[0][0], cs[1][0]
    dev = Kst[0].device
    scale = 1.0 / math.sqrt(f.D)
    h = f.mm.embed_tokens(torch.tensor(new_ids, device=dev))
    ipos = torch.arange(p0, P, device=dev)
    jall = torch.arange(P, device=dev)
    for l, layer in enumerate(f.mm.layers):
        q, k, v = f.qkv(layer, h)
        Kst[l][p0:P], Vst[l][p0:P] = k, v
        Kx = TE.rp(Kst[l][:P].float(), cos[:P], sin[:P])
        qt = TE.rp(q.float(), cos[p0:P], sin[p0:P]) * scale
        o = attend(qt, [(Kx, Vst[l][:P].float(), lambda i0, i1: jall[None, :] <= ipos[i0:i1, None])])
        h = f.post(layer, h, o.to(torch.bfloat16).view(n, -1))
        del Kx
    if gen == 0:
        return []
    nxt = f.logits(h[-1:]).argmax(-1)
    path = [nxt.item()]
    del h
    cos, sin = cs
    for t in range(gen - 1):  # --- copy of tau_eval.prefill_and_generate's decode loop
        if path[-1] in EOS:
            break
        p = P + t
        h = f.mm.embed_tokens(nxt)
        for l, layer in enumerate(f.mm.layers):
            q, k, v = f.qkv(layer, h)
            Kst[l][p], Vst[l][p] = k[0], v[0]
            qr = TE.rp(q.float(), cos[0, p:p + 1], sin[0, p:p + 1]).to(torch.bfloat16)
            kr = TE.rp(Kst[l][:p + 1].float(), cos[0, :p + 1], sin[0, :p + 1]).to(torch.bfloat16)
            qq = qr.view(f.Hkv, f.G, f.D)[None]
            o = F.scaled_dot_product_attention(qq, kr.transpose(0, 1)[None], Vst[l][:p + 1].transpose(0, 1)[None])
            h = f.post(layer, h, o.reshape(1, -1))
        nxt = f.logits(h).argmax(-1)
        path.append(nxt.item())
    return path


def ref_in_pred(pred, ref):
    refs = ref if isinstance(ref, list) else [ref]
    return all(str(r) in pred for r in refs)


def agg_turns(recs, specs, gammas, G):
    """recs: list of turn records with drafts -> {n_turns, mean_N, target score, drafts: tau_g*, alpha_step}."""
    recs = [r for r in recs if "drafts" in r]
    out = {"n_turns": len(recs)}
    if not recs:
        return out
    out["mean_N"] = sum(r["N"] for r in recs) / len(recs)
    sc = [r["score"] for r in recs if r["score"] is not None]
    out["target_score_mean"] = sum(sc) / len(sc) if sc else None
    out["target_ref_in_pred"] = sum(r["ref_in_pred"] for r in recs) / len(recs)
    out["target_tf_vs_gen"] = sum(r["target_tf_vs_gen"] for r in recs) / len(recs)
    out["drafts"] = {}
    for n in specs:
        A = {"alpha_step": [sum(r["drafts"][n]["match_rate_step"][m] * r["N"] for r in recs) / sum(r["N"] for r in recs)
                            for m in range(G)]}
        for g in gammas:
            for suf in ("", "_f32"):
                toks = sum(r["drafts"][n][f"g{g}{suf}"][0] for r in recs)
                its = sum(r["drafts"][n][f"g{g}{suf}"][1] for r in recs)
                A[f"tau_g{g}{suf}"] = toks / its
            # cap = tau of a draft that matches everywhere (rounds are cut at the end of each short answer)
            A[f"tau_g{g}_cap"] = sum(r["N"] for r in recs) / sum(-(-r["N"] // (g + 1)) for r in recs)
        out["drafts"][n] = A
    return out


def run(a, f, tok, specs, kvqs, Kst, Vst, cs, out_dir, t0):
    path_in = a.multiturn
    if not os.path.exists(path_in):
        path_in = os.path.join(OUTROOT, "e2e_real", "scbench", f"prompts_{a.multiturn}_ctx{a.ctx}.json")
    stem = os.path.basename(path_in)[len("prompts_"):-len(".json")]
    recs = json.load(open(path_in))
    out_path = os.path.join(out_dir, f"tau_{a.run}_mt_{stem}.json")
    if os.path.exists(out_path):
        print("exists, skip", out_path, flush=True)
        return
    gammas = list(range(1, a.G + 1))
    maxT = Kst[0].shape[0]
    res = {"config": {**vars(a), "prompt_file": path_in, "specs": specs, "model": MODEL,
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
        TE.SNAP["p0"] = None
        trec = []
        for ti, turn in enumerate(turns):
            t1 = time.time()
            if ti == 0:
                path = TE.prefill_and_generate(f, torch.tensor(cur, device="cuda"), a.gen, Kst, Vst, cs)
                TE.SNAP["p0"] = len(cur)  # == P for turn 1 (tf_pass unchanged); fixes the SnapKV window start later
            else:
                p0 = len(cur)
                cur += list(turn["q_ids"])
                path = extend_and_generate(f, turn["q_ids"], p0, a.gen, Kst, Vst, cs)
            P = len(cur)
            t2 = time.time()
            pred, npred = scb_score.official_pred(tok, path, turn["max_new"], EOS)
            r = {"turn": ti, "subtask": turn["subtask"], "P": P, "q_len": len(turn["q_ids"]), "gen": len(path),
                 "ended_eos": bool(path) and path[-1] in EOS, "text": tok.decode(path, skip_special_tokens=True),
                 "pred_official": pred, "official_max_new": turn["max_new"],
                 "pred_cut_by_gen": not (path and path[-1] in EOS) and len(path) < turn["max_new"],
                 "score": scb_score.score(turn["subtask"], pred, turn["ref"]), "scorer": scb_score.NAME.get(turn["subtask"]),
                 "ref_in_pred": ref_in_pred(pred, turn["ref"]), "answer_in_prompt": turn.get("answer_in_prompt")}
            if len(path) < a.min_gen + 1:
                r["skipped"] = True
                trec.append(r)
                print(c["id"], "turn", ti, "skip (gen", len(path), ")", flush=True)
                continue
            full = torch.tensor(cur + path, device="cuda")
            TE.TIMES = {}
            tgt, preds = TE.tf_pass(f, full, P, Kst, Vst, cs, specs, kvqs, a.G)
            N = tgt.shape[0]
            r.update(N=N, target_tf_vs_gen=(tgt == torch.tensor(path[1:], device="cuda")).float().mean().item(),
                     group_s=TE.TIMES, gen_s=t2 - t1, tf_s=time.time() - t2, drafts={})
            for n, pr in preds.items():
                mt = (pr == tgt[None])
                matches = mt.tolist()
                d = {"match_rate_step": mt.float().mean(1).tolist()}
                if n in a.dump_matches:
                    d["matches"] = [[int(x) for x in row] for row in matches]
                for g in gammas:
                    d[f"g{g}"] = TE.walk(matches, g, N)
                    d[f"g{g}_f32"] = TE.walk(matches, g, min(N, 32))
                r["drafts"][n] = d
            trec.append(r)
            torch.cuda.empty_cache()
            print(c["id"], "turn", ti, "P", P, "gen", len(path), f"gen {t2 - t1:.0f}s tf {time.time() - t2:.0f}s",
                  "score", r["score"], {n: round(d[f"g{a.G}"][0] / d[f"g{a.G}"][1], 2) for n, d in r["drafts"].items()},
                  f"peak {torch.cuda.max_memory_allocated() / 2**30:.1f}GiB", flush=True)
        TE.SNAP["p0"] = None
        res["per_prompt"].append({"id": c["id"], "task": c["task"], "P1": len(c["prefix_ids"]) + len(turns[0]["q_ids"]),
                                  "P_final": len(cur), "n_turns": len(turns), "turns": trec})
        json.dump(res, open(out_path + ".partial", "w"))
    per = res["per_prompt"]
    allt = [t for p in per for t in p["turns"]]
    nt = max((p["n_turns"] for p in per), default=0)
    res["agg"] = {"n_prompts": len(per), "n_turns_skipped": sum(bool(t.get("skipped")) for t in allt),
                  "turns_ge2": agg_turns([t for t in allt if t["turn"] >= 1], specs, gammas, a.G),
                  "turn1": agg_turns([t for t in allt if t["turn"] == 0], specs, gammas, a.G),
                  "all": agg_turns(allt, specs, gammas, a.G),
                  "per_turn": {str(i + 1): agg_turns([t for t in allt if t["turn"] == i], specs, gammas, a.G)
                               for i in range(nt)}}
    res["wall_s"] = time.time() - t0
    json.dump(res, open(out_path, "w"), indent=1)
    A = res["agg"]["turns_ge2"].get("drafts", {})
    print("AGG turns>=2", json.dumps({n: round(v[f"tau_g{a.G}"], 2) for n, v in A.items()}), "turn1",
          json.dumps({n: round(v[f"tau_g{a.G}"], 2) for n, v in res["agg"]["turn1"].get("drafts", {}).items()}), flush=True)
    print("done", out_path, f"{time.time() - t0:.0f}s", flush=True)
