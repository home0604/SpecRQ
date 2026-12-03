"""E7 magicvq v10: end-to-end (output-distribution) fine-tuning of the 'p' VQ KV draft codebooks (AQLM-style global
fine-tune on top of the layer-local rqd_train.py codebooks).

Draft = the target's weights reading a VQ-coded KV (format 'p', see rqd_train.py: post-RoPE K / V, per-(layer, K/V,
kv-head) mu / sd, d 8, K 256 per stage, level L = first L stages), bf16 sinks (j < 16) and a bf16 recent window.
Exactly the step-1 draft of tau_eval's "vq..L<k>+r<R>" round semantics: a draft query at position i reads, at every
layer, the TARGET's context KV j <= i - 1 (exact for j < 16 and j > i - R, VQ-coded otherwise) plus its own K / V at i
(computed from the draft's hidden state, bf16-exact). So the draft forward is a query-only forward: only the n sampled
query positions carry draft hidden states (no block-causal approximation; the per-query R window is exact).

Per step (sequence ids [T], cached exact pre-RoPE K / V of all layers from a bf16 prefill, reused for --inner steps):
  RoPE offset off ~ U[0, 32768 - T) (as rqd_train); n query positions (uniform over [T/4, T); instruction sequences:
  half from the target-generated region);
  teacher = the same query-only forward with all context KV exact (== the target's next-token distribution);
  draft   = query-only forward with VQ context (STE through the nearest-codeword assignment, as rqd_train.Q), per-layer
            gradient checkpointing; trainable: codebooks of the read stages + mu / sd (weights frozen);
  loss    = kl : KL(p_target || p_draft)            (forward KL, mean over positions)
            ce : CE(target top-1) + beta * relu(delta - margin), margin = log p_d(y) - max_{k != y} log p_d(k)
            tv : total variation 0.5 |p_t - p_d|_1    (sampling-SD acceptance = 1 - TV)
  nested (--nest W, level 2): W * loss(stage 1) + loss(stages 1+2) (two draft forwards; --nest_norm divides each term
  by its initial held-out value); --nest_lag EPS: min loss(1+2) s.t. loss(1) <= (1 + EPS) loss_ref(1), loss_ref =
  stage-1 loss of --lag_ref (t1w) on the same batch, W = Lagrange multiplier (as rqd_train v9).
Logged: train KL / top-1 / TV / CE per step, held-out (disjoint sequences, fixed offset and positions) every
--eval_every steps at every level read by the codebook (L1 also for level-2 codebooks: the nested prefix).

Modes:  prep  : build train / held-out token sequences (PG-19 books < 40k tokens never used by any eval, pile-val
                held-out end, LongBench 2wikimqa / musique (quote instruction) and narrativeqa (summary instruction) with
                the target's greedy output appended) -> <paths.rqd_seqs>/seqs_T<T>.pt
        train : fine-tune -> <paths.cb_dir>/cb_d8K256x2_post_cn_<tag>.{pt,json}
        eval  : held-out metrics of codebook files (--eval_cb TAG=PATH ...)
E11 H4 (opt-in, every default path unchanged): --bmu N (block-mean normalisation inside Q, see rqd_train; global mu frozen,
codebook + sd trained, d from the file), --max_pos P (RoPE offset ~ U[0, P - T), default 32768), --out_prefix (file name
prefix, default cb_d8K256x2_post_cn_), --sel_key (held-out metric for the best checkpoint; default: kl, ce for --loss ce),
--eval_level (eval mode: read level, default 2 with L1 and L2 reported); with --bmu the held-out metrics add margin_mean.
Restructure step 2d (2026-12-03): the training / eval code (query-only forward, losses, Runner, train, evaluate, save_cb)
lives in specrq/train/e2e.py; this file keeps the CLI and the data prep (prep mode, uses lb_tasks) and re-exports the names.
Usage: python experiments/26_magicvq/rqd_e2e.py prep --T 8192
       python experiments/26_magicvq/rqd_e2e.py train --tag e2e_kl_l2 --level 2 --init <t2w.pt> --steps 300
"""
import argparse
import glob
import json
import os
import random
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import tau_eval as TE  # noqa: E402
from mv_common import MODEL, PG19  # noqa: E402
from specrq.train.data import SINKS, rope  # noqa: E402,F401
from specrq.train.finetune import CBDIR, Q  # noqa: E402,F401  (same quantizer / STE as the layer-local training)

from specrq import paths as SP  # noqa: E402  (repo root on sys.path via mv_common)

DATA = SP.get("rqd_seqs")
QUOTE_T = ("Answer the question based on the given passages. First state the answer in one sentence. Then quote, word "
           "for word, every sentence from the passages that supports the answer, one quote per line, each prefixed with "
           "its passage number.\n\nThe following are given passages.\n{context}\n\nAnswer the question based on the "
           "given passages. First state the answer in one sentence, then give the verbatim supporting quotes with "
           "their passage numbers.\n\nQuestion: {input}\nAnswer:")
STORY_T = ("You are given a story. Summarize the story in detail: the main characters, the setting and the most "
           "important events in order.\n\nStory:\n{context}\n\nNow, summarize the story in detail.\n\nSummary:")


# ------------------------------------------------------------------------------------------------ data (prep)
def pg19_books(tok, T, n_win):
    """PG-19 test books with T - 1 <= tokens(text[:600k]) and tokens < 40k (the rqd_collect rule: never selected by
    tau_eval / e2e (>= 41984) or the synthetic haystacks (>= 40000)); windows BOS + ids[w (T-1) : (w+1) (T-1)]."""
    import pandas as pd
    df = pd.concat(pd.read_parquet(f) for f in sorted(glob.glob(f"{PG19}/*.parquet")))
    out = []
    for i, text in enumerate(df["text"]):
        ids = tok(text[:600000], add_special_tokens=False).input_ids
        n4 = len(tok(text[:400000], add_special_tokens=False).input_ids)
        if T - 1 <= len(ids) < 40000 and n4 < 40000:
            ws = [(f"pg19_row{i}_w{w}", [tok.bos_token_id] + ids[w * (T - 1):(w + 1) * (T - 1)])
                  for w in range(min(n_win, len(ids) // (T - 1)))]
            out.append(ws)
    return out  # per book: list of windows


def instr_prompts(tok, T, gen, n_per):
    from lb_tasks import _finish
    out = {}
    for name, files, templ in (("2wikimqa", ("2wikimqa", "2wikimqa_e"), QUOTE_T), ("musique", ("musique",), QUOTE_T),
                               ("narrativeqa", ("narrativeqa",), STORY_T)):
        rows = []
        for f in files:
            rows += [json.loads(l) for l in open(f"{SP.get('longbench')}/{f}.jsonl")]
        rng = random.Random(10)
        rng.shuffle(rows)
        seen, lst = set(), []
        for r in rows:
            if r["_id"] in seen:
                continue
            seen.add(r["_id"])
            L = len(tok(r["context"], add_special_tokens=False).input_ids)
            if L < 0.6 * (T - gen):
                continue
            ids = _finish(tok, "hotpotqa_q", templ.format(context=r["context"], input=r.get("input", "")), T - gen)
            lst.append((f"{name}_{r['_id']}", ids))
            if len(lst) >= n_per:
                break
        out[name] = lst
    return out


def prep(a):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    torch.backends.cuda.matmul.allow_tf32 = False
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(MODEL)
    books = pg19_books(tok, a.T, 2)
    print("pg19 books", len(books), [len(b) for b in books], f"{time.time() - t0:.0f}s", flush=True)
    hb = books[-a.ho_pg19:]  # held-out = different books
    train = [("pg19",) + w for b in books[:-a.ho_pg19] for w in b]
    held = [("pg19",) + b[0] for b in hb]
    sys.path.insert(0, os.path.join(HERE, "..", "..", "specrq", "dbd"))
    from src.datautils import get_pile_val
    ws = get_pile_val(a.n_pile + a.ho_pile, a.T, tok, heldout=True)
    pile = [("pile", f"pile_heldout{i}", w[0].tolist()) for i, w in enumerate(ws)]
    train += pile[:a.n_pile]
    held += pile[a.n_pile:]
    ins = instr_prompts(tok, a.T, a.gen, a.n_instr + a.ho_instr)
    print("instr", {k: len(v) for k, v in ins.items()}, f"{time.time() - t0:.0f}s", flush=True)
    model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.bfloat16, local_files_only=True).cuda().eval()
    f = TE.M(model)
    maxT = a.T + 8
    cs = f.cos_sin(torch.arange(maxT, device="cuda"))
    Kst = [torch.empty(maxT, f.Hkv, f.D, device="cuda", dtype=torch.bfloat16) for _ in range(f.nl)]
    Vst = [torch.empty(maxT, f.Hkv, f.D, device="cuda", dtype=torch.bfloat16) for _ in range(f.nl)]
    for src, lst in ins.items():
        for k, (name, ids) in enumerate(lst):
            path = TE.prefill_and_generate(f, torch.tensor(ids, device="cuda"), a.gen, Kst, Vst, cs)
            rec = ("instr_" + src, name, ids + path, len(ids))
            (train if k < a.n_instr else held).append(rec)
            print(src, k, len(ids), len(path), repr(tok.decode(path[:40])), f"{time.time() - t0:.0f}s", flush=True)
    seqs = lambda L: [{"src": r[0], "name": r[1], "ids": r[2], "P": r[3] if len(r) > 3 else len(r[2])} for r in L]
    out = {"T": a.T, "gen": a.gen, "train": seqs(train), "heldout": seqs(held), "args": vars(a)}
    os.makedirs(DATA, exist_ok=True)
    torch.save(out, f"{DATA}/seqs_T{a.T}.pt")
    print("saved", len(out["train"]), "train", len(out["heldout"]), "held-out", f"{time.time() - t0:.0f}s", flush=True)


# ------------------------------------------------------------------------------------------------ model pieces, train / eval
# prefill_kv ... evaluate moved to specrq/train/e2e.py and sample_qpos to specrq/train/data.py (restructure step 2d);
# re-exported unchanged (v17_rqd_e2e uses Runner / qforward / dist_metrics / sample_qpos).
from specrq.train.data import sample_qpos  # noqa: E402,F401
from specrq.train.e2e import (Ctx, Runner, dist_metrics, evaluate, layer_fn, load_cb_qsets, prefill_kv,  # noqa: E402,F401
                              qattn, qforward, save_cb, train)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["prep", "train", "eval"])
    ap.add_argument("--T", type=int, default=8192)
    ap.add_argument("--gen", type=int, default=256)
    ap.add_argument("--ho_pg19", type=int, default=4)
    ap.add_argument("--n_pile", type=int, default=24)
    ap.add_argument("--ho_pile", type=int, default=4)
    ap.add_argument("--n_instr", type=int, default=16, help="per instruction source (2wikimqa, musique, narrativeqa)")
    ap.add_argument("--ho_instr", type=int, default=3)
    ap.add_argument("--tag", default="e2e_dbg")
    ap.add_argument("--level", type=int, default=2)
    ap.add_argument("--R", type=int, default=128)
    ap.add_argument("--init", default=f"{CBDIR}/cb_d8K256x2_post_cn_t2w.pt")
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--nq", type=int, default=256)
    ap.add_argument("--nq_eval", type=int, default=256)
    ap.add_argument("--inner", type=int, default=4, help="optimizer steps per prefilled sequence")
    ap.add_argument("--eval_off", type=int, default=16384)
    ap.add_argument("--eval_every", type=int, default=50)
    ap.add_argument("--log_every", type=int, default=5)
    ap.add_argument("--loss", default="kl", choices=["kl", "ce", "tv", "klce"])
    ap.add_argument("--beta", type=float, default=1.0)
    ap.add_argument("--delta", type=float, default=1.0)
    ap.add_argument("--nest", type=float, default=None)
    ap.add_argument("--nest_norm", action="store_true")
    ap.add_argument("--nest_lag", type=float, default=None)
    ap.add_argument("--lag_eta", type=float, default=0.1)
    ap.add_argument("--lag_ref", default=f"{CBDIR}/cb_d8K256x2_post_cn_t1w.pt")
    ap.add_argument("--freeze_s1", action="store_true")
    ap.add_argument("--no_stats", action="store_true")
    ap.add_argument("--tf32", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--eval_cb", nargs="*", default=None)
    ap.add_argument("--bmu", type=int, default=0, metavar="N", help="E11 H4: block-mean normalisation (bmu_tau semantics)")
    ap.add_argument("--max_pos", type=int, default=32768, help="E11 H4: RoPE offset ~ U[0, max_pos - T)")
    ap.add_argument("--out_prefix", default="cb_d8K256x2_post_cn_", help="E11 H4: output file prefix")
    ap.add_argument("--sel_key", default=None, choices=["kl", "tv", "ce"], help="E11 H4: best-checkpoint metric")
    ap.add_argument("--eval_level", type=int, default=None, help="E11 H4: eval mode read level (default 2: L1 and L2)")
    a = ap.parse_args()
    if a.mode == "prep":
        return prep(a)
    if a.mode == "eval":
        return evaluate(a)
    train(a)


if __name__ == "__main__":
    main()
