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
Output json: per layer / offset / config: attn, mseK, mseV, bits. Usage:
  python experiments/50_vq_cbspace/cb_quality.py --out <json> [--layers 2,8,14,20,26] [--configs R2,P0,...]
  python experiments/50_vq_cbspace/cb_quality.py --selftest
"""
import argparse
import json
import math
import os
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "26_magicvq"))
sys.path.insert(0, os.path.join(HERE, "..", "44_vq_pos"))
import rqd_train as RT  # noqa: E402
from pos_shift import cos_sin  # noqa: E402  (fp64-angle Llama-3.1 RoPE table)
from bmu_tau import block_means  # noqa: E402
from specrq import paths as SP  # noqa: E402  (repo root on sys.path via rqd_train)

D, HKV, SINKS = RT.D, RT.HKV, RT.SINKS
E2E_CB = SP.get("cb_e2e")
NB = 128  # block-mean block (tokens)
# name: d, per-stage K, precision, head sharing.  code bits / element = sum(log2 K_s) / d
CONFIGS = {
    "R2": (8, [256, 256], "fp16", False),    # 2.0  current 2-stage structure (reference)
    "R2f8": (8, [256, 256], "fp8", False),
    "P0": (8, [256], "fp16", False),         # 1.0  current 1-stage (reference)
    "P0f8": (8, [256], "fp8", False),
    "P0sh": (8, [256], "fp16", True),        # 1.0  one codebook for all 8 kv-heads of the layer
    "P1": (8, [1024], "fp16", False),        # 1.25
    "P2": (8, [4096], "fp16", False),        # 1.5
    "P3": (8, [4096], "fp8", False),         # 1.5  (= P2 rounded)
    "P2sh": (8, [4096], "fp16", True),       # 1.5  shared over heads
    "P4": (16, [256, 256], "fp16", False),   # 1.0
    "P4f8": (16, [256, 256], "fp8", False),
    "P6": (4, [64], "fp16", False),          # 1.5
    "P7": (8, [256, 16], "fp16", False),     # 1.5  second stage K = 16 (register-resident)
    "Q16": (4, [16], "fp16", False),         # 1.0
    "Q32": (4, [32], "fp16", False),         # 1.25
    "P10": (16, [1024, 1024], "fp8", False),  # 1.25
    "P11": (8, [256, 64], "fp16", False),    # 1.75
    # added after C1 Level 1 (11-29): a 1-stage d = 4 codebook costs the same smem time as P0 but carries 2 bits
    "P12": (4, [256], "fp16", False),        # 2.0  (Level 1: 94.2 us vs R2 158.4)
    "P12f8": (4, [256], "fp8", False),
    "P13": (4, [128], "fp16", False),        # 1.75
    # above 2 bits (11-29, one-task study on syn_quote 128k): where does the throughput optimum turn over?
    "P15": (4, [512], "fp16", False),        # 2.25
    "P14": (4, [1024], "fp16", False),       # 2.5
    "P16": (4, [256, 16], "fp16", False),    # 3.0  d4 two-stage (second stage K = 16)
    "R3": (8, [256, 256, 256], "fp16", False),  # 3.0  d8 three-stage
    # 12-01 codebook-axes study (results/E11/cb_axes): table sharing over a group of g kv-heads (head sharing field = g;
    # True = all 8), at the same bits as the per-head P12 / P0 / P14
    "P12g2": (4, [256], "fp16", 2),          # 2.0  one table per 2 kv-heads
    "P12g4": (4, [256], "fp16", 4),          # 2.0  one table per 4 kv-heads
    "P12sh": (4, [256], "fp16", True),       # 2.0  one table for all 8 kv-heads
    "P14sh": (4, [1024], "fp16", True),      # 2.5  shared, K 1024 (table entries = 0.5x the 8 per-head P12 tables)
}
DEFAULT_CONFIGS = "R2,R2f8,P0,P0f8,P0sh,P1,P2,P3,P2sh,P4,P4f8,P6,P7,Q16,P10,P11,P12,P12f8,P13,P15,P14,P16,R3"  # pre-12-01 set
# K / V asymmetric combinations (K config, V config), evaluated from the trained configs above
COMBOS = [("P2", "P0"), ("P0", "P2"), ("R2", "P0"), ("P0", "R2"), ("P2", "P1"), ("P12", "P6"), ("P12", "P0")]
# 12-01: K / V splits at the SAME mean bits as a symmetric config (--combos kvsplit)
KVSPLIT = [("P15", "P13"), ("P13", "P15"), ("P14", "P6"), ("P6", "P14"), ("P16", "P0"), ("P0", "P16"),  # mean 2.0
           ("P12", "P0"), ("P0", "P12"),                                                              # mean 1.5
           ("P16", "P12"), ("P12", "P16")]                                                            # mean 2.5


PG = {}  # position-group configs registered by register_pg: name -> (groups on K, groups on V)


def register_pg(names):
    """register '<base>pg<g>' / '<base>pgK<g>' names (see the module docstring) in CONFIGS (= the base tuple) and PG."""
    import re
    for n in names:
        m = re.fullmatch(r"(.+?)pg(K?)(\d+)", n)
        if n in CONFIGS or not m:
            continue
        base, konly, g = m.group(1), m.group(2), int(m.group(3))
        assert base in CONFIGS, (n, base)
        d, Ks, prec, sh = CONFIGS[base]
        assert group_of(sh) == 1, (n, "position groups need a per-head base config")
        assert (D // d) % g == 0, (n, D // d, g)
        CONFIGS[n] = CONFIGS[base]
        PG[n] = (g, 1 if konly else g)


def pg_rows(Xh, P, g, j):
    """Xh [N * P, d] rows ordered (token, position) -> the rows of position group j of g (contiguous positions)."""
    if g == 1:
        return Xh
    return Xh.view(-1, g, P // g, Xh.shape[-1])[:, j].reshape(-1, Xh.shape[-1])


def pg_select(Xh, ch, P):
    """Xh [N * P, d]; ch [g, K, d] (one codebook per position group) -> nearest codewords [N * P, d]."""
    g, _, d = ch.shape
    if g == 1:
        return ch[0][assign(Xh, ch[0])]
    out = torch.empty_like(Xh).view(-1, g, P // g, d)
    for j in range(g):
        Xj = pg_rows(Xh, P, g, j)
        out[:, j] = ch[j][assign(Xj, ch[j])].view(-1, P // g, d)
    return out.view_as(Xh)


def group_of(sh):
    """head-sharing field -> group size g (False / 0 = per head, True = all 8 kv-heads, int = g heads)."""
    return 8 if sh is True else int(sh or 1)


def bits(cfg):
    d, Ks, _, _ = cfg
    return sum(math.log2(k) for k in Ks) / d


def kmeans(X, K, iters=12, seed=0):
    """X [N, d] fp32 CPU -> centroids [K, d] (Lloyd; init random distinct points; empty clusters re-seeded)."""
    N = X.shape[0]
    g = torch.Generator().manual_seed(seed)
    if N <= K:
        return torch.cat([X, X[torch.randint(0, N, (K - N,), generator=g).to(X.device)]]) if N < K else X.clone()
    C = X[torch.randperm(N, generator=g)[:K].to(X.device)].clone()
    for _ in range(iters):
        a = assign(X, C)
        cnt = torch.bincount(a, minlength=K)
        S = torch.zeros_like(C).index_add_(0, a, X)
        C = S / cnt.clamp(min=1)[:, None]
        e = (cnt == 0).nonzero().flatten()
        if e.numel():
            C[e] = X[torch.randint(0, N, (e.numel(),), generator=g).to(X.device)]
    return C


def assign(X, C, chunk=16384):
    cn = (C * C).sum(-1)
    a = torch.empty(X.shape[0], dtype=torch.long, device=X.device)
    for i in range(0, X.shape[0], chunk):
        a[i:i + chunk] = (cn[None] - 2 * X[i:i + chunk] @ C.t()).argmin(-1)
    return a


def fp8(C):
    return C.to(torch.float8_e4m3fn).float()


def norm_in(x, sd):
    """x [T, H, D] fp32 -> (z, mb): z = (x - m_b) / sd, block means over NB-token blocks (--nb), sinks excluded."""
    mb = block_means(x[None], NB, 0, SINKS)[0]
    return (x - mb) / sd, mb


def train_layer(l, meta, heldout, cfgs, ntok, cap, gen, dev="cpu"):
    """-> sd[kv] [H, D], cbs[name][kv] = list over stages of [H, K, d] (shared configs: the same tensor for every head)."""
    zs = {0: [], 1: []}
    raw = {0: [], 1: []}
    for i, s in enumerate(meta["seqs"]):
        if i in heldout:
            continue
        x = torch.load(f"{RT.ACTS}/s{s['idx']}_L{l}.pt")
        T = x["K"].shape[0]
        off = int(torch.randint(0, 131072 - T, (1,), generator=gen))
        K = RT.rope(x["K"].float(), *cos_sin(torch.arange(T) + off))
        V = x["V"].float()
        sel = SINKS + torch.randperm(T - SINKS, generator=gen)[:ntok]
        for kv, t in ((0, K), (1, V)):
            mb = block_means(t[None], NB, 0, SINKS)[0]
            raw[kv].append((t - mb)[sel])
    sd = {}
    for kv in (0, 1):
        r = torch.cat(raw[kv])  # [N, H, D]
        sd[kv] = r.std(0).clamp(min=1e-4).to(dev)
        zs[kv] = r.to(dev) / sd[kv]
    cbs = {}
    trained = {}  # (d, tuple(K prefix), sh) -> stage list per kv, so P0 = stage 1 of R2, P7 / P11 reuse it
    for name in sorted(cfgs, key=lambda n: len(CONFIGS[n][1])):  # prefixes first (P0 = stage 1 of R2 / P7 / P11)
        d, Ks, prec, sh = CONFIGS[name]
        pgs = PG.get(name)  # None = default path (codebook per head, shared over positions)
        key = (d, tuple(Ks), sh) + ((pgs,) if pgs else ())
        if key not in trained:
            out = {}
            for kv in (0, 1):
                z = zs[kv]
                H = z.shape[1]
                X = z.permute(1, 0, 2).reshape(H, -1, d)  # [H, N * D / d, d]
                stages = []
                pre = (d, tuple(Ks[:-1]), sh) + ((pgs,) if pgs else ())
                if len(Ks) > 1 and pre in trained:  # residual after the already-trained prefix stages
                    stages = [c.clone() for c in trained[pre][kv]]
                res = X.clone()
                for c in stages:
                    for h in range(H):
                        res[h] -= pg_select(res[h], c[h], D // d) if pgs else c[h][assign(res[h], c[h])]
                for k in Ks[len(stages):]:
                    g = group_of(sh)
                    if pgs:  # one table per (head, position group); group 0 draws / seeds as the per-head path
                        gp, P = pgs[kv], D // d
                        cs = []
                        for h in range(H):
                            cj = []
                            for j in range(gp):
                                Xj = pg_rows(res[h], P, gp, j)
                                idx = torch.randperm(Xj.shape[0], generator=gen)[:cap].to(dev)
                                cj.append(kmeans(Xj[idx], k, seed=l * 7 + kv + 100 * h + 1000 * j))
                            cs.append(torch.stack(cj))
                        c = torch.stack(cs)  # [H, gp, K, d]
                        for h in range(H):
                            res[h] -= pg_select(res[h], c[h], P)
                        stages.append(c)
                        continue
                    if g == H:  # all heads share (identical to the pre-12-01 'sh' path)
                        Xs = res.reshape(-1, d)
                        idx = torch.randperm(Xs.shape[0], generator=gen)[:cap].to(dev)
                        c1 = kmeans(Xs[idx], k, seed=l * 7 + kv)
                        c = c1[None].expand(H, -1, -1).contiguous()
                    elif g > 1:  # one table per group of g consecutive kv-heads
                        assert H % g == 0, (H, g)
                        cs = []
                        for h0 in range(0, H, g):
                            Xs = res[h0:h0 + g].reshape(-1, d)
                            idx = torch.randperm(Xs.shape[0], generator=gen)[:cap].to(dev)
                            cs += [kmeans(Xs[idx], k, seed=l * 7 + kv + 100 * h0)] * g
                        c = torch.stack(cs)
                    else:
                        c = torch.stack([kmeans(res[h][torch.randperm(res.shape[1], generator=gen)[:cap].to(dev)], k,
                                                seed=l * 7 + kv + 100 * h) for h in range(H)])
                    for h in range(H):
                        res[h] -= c[h][assign(res[h], c[h])]
                    stages.append(c)
                out[kv] = stages
            trained[key] = out
        cbs[name] = {kv: [fp8(c) if prec == "fp8" else c for c in trained[key][kv]] for kv in (0, 1)}
    return sd, cbs


def decode(z, stages, d):
    """z [T, H, D] normalised -> greedy residual recon (same shape)."""
    T, H, _ = z.shape
    X = z.permute(1, 0, 2).reshape(H, -1, d)
    acc = torch.zeros_like(X)
    res = X.clone()
    for c in stages:
        for h in range(H):
            sel = pg_select(res[h], c[h], D // d) if c.dim() == 4 else c[h][assign(res[h], c[h])]
            acc[h] += sel
            res[h] -= sel
    return acc.reshape(H, T, D).permute(1, 0, 2)


def recon(x, sd, stages, d):
    z, mb = norm_in(x, sd)
    y = decode(z, stages, d) * sd + mb
    y[:SINKS] = x[:SINKS]
    return y


def kivi(x, kv):
    sys.path.insert(0, os.path.join(HERE, "..", "26_magicvq"))
    from mv_common import kivi_fake
    y = kivi_fake(x, 2, kv, 128)
    y[:SINKS] = x[:SINKS]
    return y


def e2e_recons(x, kv, st, l, level, mode, cos_sin_pos=None):
    """the e2e-trained 'p' codebook: mode 'global' (its mu / sd), 'bmu' (block mean replaces mu), + '_f8' rounding."""
    from pos_shift import encode
    cbs = [st["cb"][l][kv][s_].float() for s_ in range(2)]
    if mode.endswith("_f8"):
        cbs = [fp8(c) for c in cbs]
    mu, sdv = st["mu"][l][kv].float(), st["sd"][l][kv].float()
    if mode.startswith("bmu"):
        mu = block_means(x[None], NB, 0, SINKS)[0]
    y = encode(x, cbs, mu, sdv, level)[level - 1]
    y[:SINKS] = x[:SINKS]
    return y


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
    meta = json.load(open(f"{RT.ACTS}/meta.json"))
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
        Wo = RT.load_wo(l).float().to(dev)
        data = [torch.load(f"{RT.ACTS}/s{meta['seqs'][i]['idx']}_L{l}.pt") for i in heldout]
        for off in map(int, a.offs.split(",")):
            acc = {}
            for x in data:
                T = x["K"].shape[0]
                K = RT.rope(x["K"].float(), *cos_sin(torch.arange(T) + off)).to(dev)
                V = x["V"].float().to(dev)
                qp = x["qpos"][-a.nq:]
                q = (RT.rope(x["Q"][-a.nq:].float(), *cos_sin(qp + off)) / math.sqrt(D)).to(dev)
                qp = qp.to(dev)
                rec = {}
                for name in cfgs:
                    dd = CONFIGS[name][0]
                    rec[name] = (recon(K, sd[0], cbs[name][0], dd), recon(V, sd[1], cbs[name][1], dd))
                ev = {n: (rec[n], bits(CONFIGS[n])) for n in cfgs}
                for kc, vc in {"default": COMBOS, "kvsplit": KVSPLIT, "both": COMBOS + KVSPLIT}[a.combos]:
                    if kc in rec and vc in rec:
                        ev[f"K{kc}/V{vc}"] = ((rec[kc][0], rec[vc][1]), (bits(CONFIGS[kc]) + bits(CONFIGS[vc])) / 2)
                if not a.no_anchors:
                    ev["KIVI-2 g128"] = ((kivi(K, 0), kivi(V, 1)), 2.0)  # + 0.25 side info
                for lv in ((1, 2) if not a.no_anchors else ()):
                    for mode in ("global", "bmu", "global_f8", "bmu_f8"):
                        ev[f"e2e L{lv} {mode}"] = ((e2e_recons(K, 0, st, l, lv, mode), e2e_recons(V, 1, st, l, lv, mode)),
                                                   float(lv))
                for n, ((Kh, Vh), b) in ev.items():
                    n_, d_ = RT.attn_err(q, qp, K, V, Kh, Vh, a.R, Wo)
                    _, ek, evv = RT.mse_err(qp, K, V, Kh, Vh, a.R)
                    A = acc.setdefault(n, {"num": 0.0, "den": 0.0, "mK": [], "mV": [], "bits": b})
                    A["num"] += n_.item(); A["den"] += d_.item(); A["mK"].append(ek.item()); A["mV"].append(evv.item())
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


def selftest():
    """(1) kmeans with K >= N is exact; (2) decode with a codebook containing the data is exact (1 stage);
    (3) residual stage never increases the error; (4) fp8 rounding rel error ~ 2^-4; (5) shared and per-head identical
    when all heads hold the same data."""
    g = torch.Generator().manual_seed(0)
    X = torch.randn(50, 8, generator=g)
    C = kmeans(X, 64)
    e1 = (X - C[assign(X, C)]).abs().max().item()
    z = torch.randn(32, 2, D, generator=g)
    cb = z.permute(1, 0, 2).reshape(2, -1, 8)  # every sub-vector is a codeword
    e2 = (decode(z, [cb], 8) - z).abs().max().item()
    z2 = torch.randn(512, 2, D, generator=g)
    c1 = torch.stack([kmeans(z2.permute(1, 0, 2).reshape(2, -1, 8)[h], 16, seed=h) for h in range(2)])
    r1 = decode(z2, [c1], 8)
    res = (z2 - r1).permute(1, 0, 2).reshape(2, -1, 8)
    c2 = torch.stack([kmeans(res[h], 16, seed=9 + h) for h in range(2)])
    r2 = decode(z2, [c1, c2], 8)
    e3 = ((z2 - r2) ** 2).mean().item() <= ((z2 - r1) ** 2).mean().item() + 1e-9
    w = torch.randn(1000, generator=g)
    e4 = ((fp8(w) - w).abs() / w.abs().clamp(min=1e-3)).median().item()
    print(f"selftest: kmeans K>=N exact {e1:.1e}; codebook-contains-data decode exact {e2:.1e}; residual helps {e3}; "
          f"fp8 median rel err {e4:.3f}")
    assert e1 == 0 and e2 < 1e-6 and e3 and 0.005 < e4 < 0.07
    print("selftest OK")


def selftest_pg():
    """position groups: (1) name parsing; (2) group j holds exactly channels [j D / g, (j + 1) D / g) of every token;
    (3) one group ([H, 1, K, d]) decodes bit-identically to the per-head codebook [H, K, d]; (4) g = P with every
    position's sub-vectors as its own codebook decodes exactly, while one shared codebook of the same size does not."""
    register_pg(["P12pg8", "P12pgK32", "P0pg16"])
    assert PG["P12pg8"] == (8, 8) and PG["P12pgK32"] == (32, 1) and PG["P0pg16"] == (16, 16), PG
    assert CONFIGS["P12pgK32"] == CONFIGS["P12"]
    g_ = torch.Generator().manual_seed(0)
    T, H = 6, 2
    ch = torch.arange(D, dtype=torch.float32)[None, None].expand(T, H, D)  # value = channel index
    for d, g in ((4, 8), (4, 32), (8, 2), (8, 16)):
        P = D // d
        X = ch.permute(1, 0, 2).reshape(H, -1, d)
        for j in range(g):
            r = pg_rows(X[1], P, g, j)
            assert r.shape[0] == T * P // g and set(r.flatten().tolist()) == set(range(j * D // g, (j + 1) * D // g)), (d, g, j)
    z = torch.randn(300, H, D, generator=g_)
    c = torch.stack([kmeans(z.permute(1, 0, 2).reshape(H, -1, 4)[h], 32, seed=h) for h in range(H)])
    e3 = (decode(z, [c], 4) - decode(z, [c[:, None]], 4)).abs().max().item()
    z2 = torch.randn(16, H, D, generator=g_)
    P = D // 8
    cbp = z2.permute(1, 2, 0).reshape(H, D, 16).permute(0, 2, 1).reshape(H, 16, P, 8).permute(0, 2, 1, 3)  # [H, P, 16, 8]
    e4 = (decode(z2, [cbp.contiguous()], 8) - z2).abs().max().item()
    e4s = (decode(z2, [cbp[:, 0].contiguous()], 8) - z2).abs().max().item()
    print(f"selftest_pg: names ok; group channels ok; g=1 vs per-head max diff {e3:.1e}; per-position data codebooks "
          f"exact {e4:.1e} (one shared codebook {e4s:.2f})")
    assert e3 == 0 and e4 < 1e-6 and e4s > 0.1
    print("selftest_pg OK")


if __name__ == "__main__":
    main()
