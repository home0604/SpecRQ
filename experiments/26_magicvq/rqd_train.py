"""E7 magicvq v6 step 2: draft-specific (attention-output) training of the 'p' RQ KV codebooks, layer-local.

Format kept EXACTLY as 'p' (cb_d8K256x2_post_cn_greedy.pt, the format of the v4b/v5 kernels): post-RoPE K (HF layout)
and V, per-(layer, K/V, kv-head) channel standardisation (mu, sd [Hkv, 128]), d = 8 sub-vectors, per-(layer, K/V,
kv-head) codebooks of 256 x 8 per stage, 2 stages, greedy nearest-codeword residual encode in the standardised space.
Trainable: the codebooks of the stages read by the target level (L1: stage 1; L2: stages 1 and 2) and mu / sd of K and
V. Assignments are recomputed every step with the current parameters (nearest codeword, not differentiated); the
gradient reaches the selected codewords and mu / sd (straight-through w.r.t. the assignment).

Objective (per layer, data from rqd_collect.py): queries q at sampled positions i (prompt positions in [T/4, T) and,
for the instruction data, the target's generated positions) attend over all keys j <= i, with
  exact bf16 KV for j < 16 (sinks), j > i - R (recent window; R = 0: only j = i) and VQ KV (level L) otherwise,
  loss = || (o_hat - o) W_o^T ||^2 / || o W_o^T ||^2   (attention output error after o_proj, summed over heads)
with o the exact attention. RoPE positions are shifted by a random offset in [0, 32768 - T] per step (the post-RoPE
codebooks must serve keys at positions up to 32k; the exact attention is offset-invariant). Held-out sequences
(one per source) give the before / after loss; a layer keeps its trained parameters only if the held-out loss drops.
Output: <paths.cb_dir>/cb_d8K256x2_post_cn_<tag>.pt (+ .json log)
--loss mse (v7 control, tag t2mw): same data / parameters / steps / lr / STE / RoPE offset / held-out rule, but the loss is
the relative reconstruction error of the VQ-coded K and V in the original (de-standardised, post-RoPE) space,
  ||K_hat - K||^2 / ||K||^2 + ||V_hat - V||^2 / ||V||^2  over positions j in [16, max(qpos) - R]
(= the positions some sampled query reads in VQ form; sinks and the R-window excluded as in the attention loss).
--eval_cb TAG=PATH ...: diagnostic only, held-out attention-output loss and K/V MSE (both objectives) per layer for each
codebook file (level / R as given); writes <CBDIR>/rqd_eval_<eval_tag>.json.
--nest W (v8, level 2, tag t12w): nested-prefix objective W * attn_loss(stage 1 only) + attn_loss(stages 1+2), so one
codebook serves the 1-bit prefix draft and the 2-bit draft (held-out rule on the same combined ratio).
v9: --init PATH (warm start from a trained codebook, e.g. t2w, incl. its mu / sd), --freeze_s1 (stage 1 and mu / sd
frozen at the init, e.g. t1w; only stage 2 trained, = dedicated prefix + residual), --layer_list (pilot subsets),
--nest_norm (nested terms divided by their init held-out values, so W is a relative priority); nested runs log the
held-out L1 and L2 losses separately (heldout_L1L2_before / _after; with --nest_lag a 3rd entry = reference L1).
--nest_lag EPS: minimise L2 s.t. L1 <= (1 + EPS) L1_ref, L1_ref = stage-1 loss of --lag_ref (t1w) on the same batch;
W (start --nest) is a Lagrange multiplier, W <- max(0, W + lag_eta (EMA_0.9(L1 / L1_ref) - 1 - EPS)) per step.
E11 H4 (opt-in, every default path unchanged): --bmu N = block-mean normalisation inside Q with the semantics of
bmu_tau.BlockMuQuant (no-sd branch): per block of N sequence positions [kN, (k+1)N) (sinks j < 16 left out of the means)
the codebook sees (x - m_b) / sd and decode adds m_b back; the global mu then cancels and is frozen (only the codebook and
sd are trained); d is taken from the codebook file (e.g. d 4 'km' files of 50_vq_cbspace/export_cb.py, single stage);
--max_pos P: RoPE offset ~ U[0, P - T) (default 32768; P > 40000 extends rope.pt with the same HF rotary table);
--out_prefix: merged file name prefix (default cb_d8K256x2_post_cn_); with --bmu, --merge starts from the --init file.
Usage: python experiments/26_magicvq/rqd_train.py --level 1 --R 128 --tag t1w --layers 0 8   (then --merge)
Restructure step 2d (2026-12-03): Q, run_layer, eval_layer, merge (specrq/train/finetune.py), attn_err / mse_err
(specrq/train/quality.py) and rope / block_mean_seq / rope_ext / load_wo (specrq/train/data.py) moved unchanged; this file
keeps the CLI and re-exports the old names (pos_shift, cb_quality, rqd_e2e, v17_*, refit, cheap, selftest_bmu use them).
"""
import argparse
import json
import os
import sys
import time

import torch

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")))  # repo root
from specrq import paths as SP  # noqa: E402  (configs/defaults.toml [paths])

# moved to specrq/train (restructure step 2d); re-exported unchanged
from specrq.train.data import (ACTS, MODEL, SINKS, D, HKV, H, d, block_mean_seq, load_wo, rope, rope_ext,  # noqa: E402,F401
                               rope_table)
from specrq.train.finetune import BASE, CBDIR, TRAIN, Q, eval_layer, merge, run_layer  # noqa: E402,F401
from specrq.train.quality import attn_err, mse_err  # noqa: E402,F401


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--level", type=int, required=True)
    ap.add_argument("--R", type=int, default=0)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--layers", type=int, nargs=2, default=[0, 32])
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--nq_step", type=int, default=256)
    ap.add_argument("--eval_off", type=int, default=8192)
    ap.add_argument("--heldout", type=int, nargs="*", default=None, help="sequence idx held out (default: last of each src)")
    ap.add_argument("--no_stats", action="store_true", help="freeze mu / sd")
    ap.add_argument("--tf32", action="store_true")
    ap.add_argument("--merge", action="store_true")
    ap.add_argument("--loss", default="attn", choices=["attn", "mse"], help="v7: mse = K/V reconstruction control")
    ap.add_argument("--nest", type=float, default=None, metavar="W",
                    help="v8: nested prefix training (level 2): loss = W * attn(stage 1) + attn(stages 1+2)")
    ap.add_argument("--init", default=None, help="v9: start codebook file (default: greedy 'p' BASE), e.g. t2w warm start")
    ap.add_argument("--freeze_s1", action="store_true", help="v9: stage 1 and mu / sd frozen (train stage 2 only)")
    ap.add_argument("--layer_list", type=int, nargs="*", default=None, help="v9: explicit layers (overrides --layers)")
    ap.add_argument("--nest_norm", action="store_true",
                    help="v9: normalise the nested terms by their init held-out values: W * L1/L1_0 + L2/L2_0")
    ap.add_argument("--nest_lag", type=float, default=None, metavar="EPS",
                    help="v9: constrained nested training, --nest = initial W (Lagrange multiplier)")
    ap.add_argument("--lag_eta", type=float, default=0.1)
    ap.add_argument("--lag_ref", default=f"{CBDIR}/cb_d8K256x2_post_cn_t1w.pt", help="v9: L1 reference codebook")
    ap.add_argument("--eval_cb", nargs="*", default=None, metavar="TAG=PATH", help="diagnostic held-out eval only")
    ap.add_argument("--bmu", type=int, default=0, metavar="N", help="E11 H4: block-mean normalisation (bmu_tau semantics)")
    ap.add_argument("--max_pos", type=int, default=32768, help="E11 H4: RoPE offset ~ U[0, max_pos - T)")
    ap.add_argument("--out_prefix", default="cb_d8K256x2_post_cn_", help="E11 H4: merged codebook file prefix")
    a = ap.parse_args()
    meta = json.load(open(f"{ACTS}/meta.json"))
    if a.heldout is None:
        last = {}
        for s in meta["seqs"]:
            last[s["src"]] = s["idx"]
        a.heldout = sorted(last.values())
    if a.merge:
        return merge(a)
    if a.eval_cb:
        rp = torch.load(f"{ACTS}/rope.pt")
        cos, sin = rp["cos"].cuda(), rp["sin"].cuda()
        if max(a.max_pos, a.eval_off + max(s["T"] for s in meta["seqs"])) > cos.shape[0]:  # E11 H4
            cos, sin = rope_ext(cos, sin, max(a.max_pos, a.eval_off + max(s["T"] for s in meta["seqs"])))
        cbs = {t: torch.load(p, weights_only=False) for t, p in (x.split("=", 1) for x in a.eval_cb)}
        res = {l: eval_layer(l, a, meta, cbs, cos, sin) for l in (a.layer_list or range(*a.layers))}
        mean = {t: {k: sum(res[l][t][k] for l in res) / len(res) for k in ("attn", "mseK", "mseV")} for t in cbs}
        print("mean", json.dumps(mean), flush=True)
        json.dump({"args": vars(a), "per_layer": res, "mean": mean},
                  open(f"{CBDIR}/rqd_eval_{a.tag}.json", "w"), indent=1)
        return
    os.makedirs(f"{TRAIN}/{a.tag}", exist_ok=True)
    torch.backends.cuda.matmul.allow_tf32 = a.tf32
    base = torch.load(a.init or BASE, weights_only=False)
    print("init", a.init or BASE, flush=True)
    lag_ref = torch.load(a.lag_ref, weights_only=False) if a.nest_lag is not None else None
    rp = torch.load(f"{ACTS}/rope.pt")
    cos, sin = rp["cos"].cuda(), rp["sin"].cuda()
    if max(a.max_pos, a.eval_off + max(s["T"] for s in meta["seqs"])) > cos.shape[0]:  # E11 H4
        cos, sin = rope_ext(cos, sin, max(a.max_pos, a.eval_off + max(s["T"] for s in meta["seqs"])))
    t0 = time.time()
    logf = open(f"{TRAIN}/{a.tag}/log_L{a.layers[0]}_{a.layers[1]}.jsonl", "a")

    def log(r):
        print(json.dumps({k: v for k, v in r.items() if k != "hist"}), r["hist"][::2], f"{time.time() - t0:.0f}s",
              flush=True)
        logf.write(json.dumps(r) + "\n"); logf.flush()
    print("heldout seqs", a.heldout, [meta["seqs"][i]["name"] for i in a.heldout], flush=True)
    for l in (a.layer_list or range(*a.layers)):
        if os.path.exists(f"{TRAIN}/{a.tag}/L{l}.pt"):
            continue
        run_layer(l, a, meta, base, cos, sin, log, lag_ref)
    print("done", f"{time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
