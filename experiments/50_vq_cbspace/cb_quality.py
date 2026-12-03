"""C1 quality screen (CPU): attention-output error of low-bit (< 2 BPA) VQ codebook structures, all trained the SAME way.

Every config: post-RoPE K and V, per-(layer, K/V) normalisation x' = (x - m_b) / sd with m_b = the per-128-token block mean
(per kv-head and channel, sinks excluded; as e44bn b128kv) and sd = the global per-(head, channel) sd of x - m_b on the
training tokens; greedy residual VQ over sub-vectors of dimension d, codebook per (layer, K/V, kv-head) shared over the
D / d sub-vector positions (as the current 'p' format), or shared over the 8 kv-heads ('sh' configs); plain k-means
(Lloyd, 12 iterations) per stage on the residual of the previous stages. Training tokens: 4096 random positions of each
of the 16 non-held-out rqd_collect sequences, each sequence rotated with a random RoPE offset in [0, 131072 - T)
(so the post-RoPE codebooks see the angles of a 128k context). fp8 configs = the fp16-trained codebook rounded to e4m3
(no retraining; = check 1 of the user's request).
Anchors: KIVI-2 g128 (scalar, 2.25 bit incl. scale / zero) and the e2e-trained codebook cb_d8K256x2_post_cn_e2enkl_w10
(levels 1 / 2, its global mu / sd and with the block mean, fp16 and fp8-rounded).
Eval (rqd_train.attn_err): held-out sequences 10, 14, 18 (16k tokens), the last 256 sampled queries, exact sinks 16 +
recent window R 128, error after o_proj (pooled ratio), at RoPE offsets 0 and 114688 (positions of a 128k context).
Position groups (12-01, opt-in): config '<base>pg<g>' (e.g. P12pg8) = <base> with the P = D / d sub-vector positions of a
kv-head split into g contiguous groups, one k-means codebook per (layer, K/V, kv-head, group) (same Lloyd / 12 iterations /
sampling / cap per (head, group, stage); group j of head h seeded l * 7 + kv + 100 h + 1000 j, so g = 1 = <base> exactly);
'<base>pgK<g>' = groups on K only, V as <base>. Positions are contiguous in the encoder layout, here 'hf' (rotate-half):
group j covers channels [j D / g, (j + 1) D / g); channel c and c + 64 form a RoPE pair of frequency index c mod 64, so
g = 2 splits the pair halves (all frequencies in each group) and g >= 4 gives frequency bands (half of the pairs each).
Codebooks of such configs are [H, g, K, d] (saved with 'pos_groups' {name: [gK, gV]}; export_cb.py expands them to per_pos).
Output json: per layer / offset / config: attn, mseK, mseV, bits.
Restructure step 2d (2026-12-03): the training (data sampling, k-means, configs, recon) lives in specrq/train (data.py,
kmeans.py) and the proxy metrics in specrq/train/quality.py; this file keeps the CLI / outputs and re-exports the old names.
kmeans / NB stay patchable module globals here: train_layer / norm_in / recon below pass them on (60_tau_pred/cheap.py
patches CQ.kmeans). Usage:
  python experiments/50_vq_cbspace/cb_quality.py --out <json> [--layers 2,8,14,20,26] [--configs R2,P0,...]
  python experiments/50_vq_cbspace/cb_quality.py --selftest
"""
import argparse
import json
import os
import sys
import time

import torch

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")))  # repo root
from specrq import paths as SP  # noqa: E402  (configs/defaults.toml [paths])
from specrq.train import data as TD  # noqa: E402
from specrq.train import kmeans as TK  # noqa: E402
from specrq.train import quality as TQ  # noqa: E402
# moved to specrq/train (restructure step 2d); re-exported unchanged
from specrq.train.data import D, HKV, SINKS, cos_sin  # noqa: E402,F401
from specrq.train.kmeans import (COMBOS, CONFIGS, DEFAULT_CONFIGS, KVSPLIT, PG, assign, bits, decode, fp8,  # noqa: E402,F401
                                 group_of, kmeans, pg_rows, pg_select, register_pg, selftest, selftest_pg)
from specrq.train.quality import e2e_recons as _e2e_recons, kivi  # noqa: E402,F401
from specrq.vq.norm import block_means  # noqa: E402,F401

E2E_CB = SP.get("cb_e2e")
NB = 128  # block-mean block (tokens); main sets it from --nb


def train_layer(l, meta, heldout, cfgs, ntok, cap, gen, dev="cpu"):
    """-> sd[kv] [H, D], cbs[name][kv] = list over stages of [H, K, d] (specrq.train.kmeans.train_layer with this
    module's NB and kmeans, looked up at call time)."""
    return TK.train_layer(l, meta, heldout, cfgs, ntok, cap, gen, dev, nb=NB,
                          kmeans_fn=lambda *a, **k: kmeans(*a, **k))


def norm_in(x, sd):
    """x [T, H, D] fp32 -> (z, mb): z = (x - m_b) / sd, block means over NB-token blocks (--nb), sinks excluded."""
    return TK.norm_in(x, sd, NB)


def recon(x, sd, stages, d):
    return TK.recon(x, sd, stages, d, NB)


def e2e_recons(x, kv, st, l, level, mode, cos_sin_pos=None):
    """the e2e-trained 'p' codebook: mode 'global' (its mu / sd), 'bmu' (block mean replaces mu), + '_f8' rounding."""
    return _e2e_recons(x, kv, st, l, level, mode, cos_sin_pos, nb=NB)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out")
    ap.add_argument("--layers", default="2,8,14,20,26")
    ap.add_argument("--configs", default=DEFAULT_CONFIGS)
    ap.add_argument("--combos", default="default", help="K / V combinations: default (COMBOS) | kvsplit (KVSPLIT) | both")
    ap.add_argument("--heldout", default="10,14,18")
    ap.add_argument("--offs", default="0,114688")
    ap.add_argument("--nq", type=int, default=256)
    ap.add_argument("--R", type=int, default=128)
    ap.add_argument("--ntok", type=int, default=4096, help="training tokens per sequence")
    ap.add_argument("--cap", type=int, default=262144, help="k-means sample cap per (head, stage)")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--selftest_pg", action="store_true", help="CPU checks of the position-group option")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--save_cb", default=None, help="dir: write per-layer codebooks + sd (L<l>.pt) for export_cb.py")
    ap.add_argument("--no_anchors", action="store_true", help="skip the KIVI / e2e-codebook anchors (CPU-only code)")
    ap.add_argument("--nb", type=int, default=128, help="block-mean block size in tokens (default 128 as before)")
    a = ap.parse_args()
    global NB
    NB = a.nb  # block-mean block size (default 128 = the previous constant)
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "32")))
    if a.selftest:
        return selftest()
    if a.selftest_pg:
        return selftest_pg()
    t0 = time.time()
    meta = json.load(open(f"{TD.ACTS}/meta.json"))
    heldout = [int(i) for i in a.heldout.split(",")]
    cfgs = a.configs.split(",")
    register_pg(cfgs)
    st = torch.load(E2E_CB, map_location="cpu", weights_only=False)
    rows = []
    for l in map(int, a.layers.split(",")):
        gen = torch.Generator().manual_seed(1000 + l)
        dev = torch.device(a.device)
        sd, cbs = train_layer(l, meta, set(heldout), cfgs, a.ntok, a.cap, gen, dev)
        if a.save_cb:
            os.makedirs(a.save_cb, exist_ok=True)
            torch.save({"sd": {kv: sd[kv].cpu() for kv in (0, 1)},
                        "cbs": {n: {kv: [c.cpu() for c in cbs[n][kv]] for kv in (0, 1)} for n in cbs},
                        "configs": {n: list(CONFIGS[n]) for n in cbs}, "args": vars(a),
                        **({"pos_groups": {n: list(PG[n]) for n in cbs if n in PG}} if any(n in PG for n in cbs) else {})},
                       f"{a.save_cb}/L{l}.pt")
        print(f"[L{l}] trained {len(cbs)} configs {time.time() - t0:.0f}s", flush=True)
        Wo = TD.load_wo(l).float().to(dev)
        data = [TD.load_acts(meta['seqs'][i]['idx'], l) for i in heldout]
        pairs = {"default": COMBOS, "kvsplit": KVSPLIT, "both": COMBOS + KVSPLIT}[a.combos]
        for off in map(int, a.offs.split(",")):
            acc = TQ.proxy_acc(l, data, off, cfgs, sd, cbs, pairs, a.nq, a.R, Wo, dev, None if a.no_anchors else st, nb=NB)
            for n, A in acc.items():
                r = {"layer": l, "off": off, "config": n, "bits": A["bits"], "attn": A["num"] / A["den"],
                     "mseK": sum(A["mK"]) / len(A["mK"]), "mseV": sum(A["mV"]) / len(A["mV"])}
                rows.append(r)
            print(f"[L{l} off {off}] " + " ".join(f"{n}={acc[n]['num'] / acc[n]['den']:.4f}" for n in acc)
                  + f" {time.time() - t0:.0f}s", flush=True)
        json.dump({"args": vars(a), "configs": {n: list(CONFIGS[n]) for n in cfgs}, "rows": rows,
                   **({"pos_groups": {n: list(PG[n]) for n in cfgs if n in PG}} if any(n in PG for n in cfgs) else {}),
                   "wall_s": time.time() - t0}, open(a.out, "w"), indent=1)
    print("saved", a.out, f"{time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
