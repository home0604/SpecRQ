"""k-means KV codebooks (the cb_quality / export_cb 'km_*' codebooks: km_p12, km_p0, km_p16, R2, pg / pgK, ...).

Objective: plain Lloyd k-means (12 iterations, init = K random distinct sample rows, empty clusters re-seeded) of the
reconstruction MSE in the normalised space z = (x - m_b) / sd (block mean m_b over nb = 128 tokens, sinks out; sd = the
per-(head, channel) sd of x - m_b on the training rows); multi-stage = greedy residual: stage s is k-means of the
residual after the already-trained stages s' < s (a config whose stage prefix is another config reuses that config's
stages, so P0 = stage 1 of R2). Codebook per (layer, K / V, kv-head) shared over the D / d sub-vector positions; head
groups of g heads ('sh' / g configs) share one table; position groups (<base>pg<g> / pgK<g>) give one table per
(head, group of contiguous positions). fp8 configs = the fp16 codebooks rounded to e4m3 (no retraining).
Seeds / RNG order (unchanged from cb_quality.py): per layer gen = Generator(1000 + l); kmeans_samples draws (offset,
positions) per sequence first, then each (kv, stage, head [, group]) draws its sample cap with gen.randperm in the loop
order below; the k-means init seed is l * 7 + kv + 100 h (+ 1000 j for position group j; head groups: 100 h0).
Moved from experiments/50_vq_cbspace/cb_quality.py (CONFIGS ... recon, selftests), restructure step 2d; train_layer is
split into data.kmeans_samples + data.normalise + train_configs (kmeans_fn / nb are parameters instead of module globals).
"""
from __future__ import annotations

import math

import torch

from .data import D, SINKS, kmeans_samples, normalise
from specrq.vq.norm import block_means

NB = 128  # default block-mean block (tokens)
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


def norm_in(x, sd, nb=NB):
    """x [T, H, D] fp32 -> (z, mb): z = (x - m_b) / sd, block means over nb-token blocks, sinks excluded."""
    mb = block_means(x[None], nb, 0, SINKS)[0]
    return (x - mb) / sd, mb


def train_configs(l, zs, cfgs, cap, gen, dev="cpu", kmeans_fn=None):
    """zs[kv] [N, H, D] normalised rows -> cbs[name][kv] = list over stages of [H, K, d] (shared configs: the same
    tensor for every head; position groups [H, g, K, d]). kmeans_fn(X, K, seed=s) defaults to kmeans."""
    kmeans_fn = kmeans_fn or kmeans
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
                                cj.append(kmeans_fn(Xj[idx], k, seed=l * 7 + kv + 100 * h + 1000 * j))
                            cs.append(torch.stack(cj))
                        c = torch.stack(cs)  # [H, gp, K, d]
                        for h in range(H):
                            res[h] -= pg_select(res[h], c[h], P)
                        stages.append(c)
                        continue
                    if g == H:  # all heads share (identical to the pre-12-01 'sh' path)
                        Xs = res.reshape(-1, d)
                        idx = torch.randperm(Xs.shape[0], generator=gen)[:cap].to(dev)
                        c1 = kmeans_fn(Xs[idx], k, seed=l * 7 + kv)
                        c = c1[None].expand(H, -1, -1).contiguous()
                    elif g > 1:  # one table per group of g consecutive kv-heads
                        assert H % g == 0, (H, g)
                        cs = []
                        for h0 in range(0, H, g):
                            Xs = res[h0:h0 + g].reshape(-1, d)
                            idx = torch.randperm(Xs.shape[0], generator=gen)[:cap].to(dev)
                            cs += [kmeans_fn(Xs[idx], k, seed=l * 7 + kv + 100 * h0)] * g
                        c = torch.stack(cs)
                    else:
                        c = torch.stack([kmeans_fn(res[h][torch.randperm(res.shape[1], generator=gen)[:cap].to(dev)], k,
                                                   seed=l * 7 + kv + 100 * h) for h in range(H)])
                    for h in range(H):
                        res[h] -= c[h][assign(res[h], c[h])]
                    stages.append(c)
                out[kv] = stages
            trained[key] = out
        cbs[name] = {kv: [fp8(c) if prec == "fp8" else c for c in trained[key][kv]] for kv in (0, 1)}
    return cbs


def train_layer(l, meta, heldout, cfgs, ntok, cap, gen, dev="cpu", nb=NB, kmeans_fn=None):
    """-> sd[kv] [H, D], cbs[name][kv] = list over stages of [H, K, d] (shared configs: the same tensor for every head).
    = data.kmeans_samples (post-RoPE, offsets up to 128k) + data.normalise + train_configs, in this RNG order."""
    raw = kmeans_samples(l, meta, heldout, ntok, gen, nb)
    sd, zs = normalise(raw, dev)
    return sd, train_configs(l, zs, cfgs, cap, gen, dev, kmeans_fn)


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


def recon(x, sd, stages, d, nb=NB):
    z, mb = norm_in(x, sd, nb)
    y = decode(z, stages, d) * sd + mb
    y[:SINKS] = x[:SINKS]
    return y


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
