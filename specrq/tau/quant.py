"""Fake-quant compressors behind the tau views (what a compressed draft reads, as dequantised K / V).

  KVQuant          'p'-format codebook file -> greedy residual VQ fake quant (specrq.vq.codec.quant_levels) per
                   (layer, side), static channel standardisation, positions < keep_first exact (attention sinks)
  BlockMuQuant     KVQuant with the 128-token (N-token) BLOCK MEAN (and optionally block sd) in place of the global mean
                   on the chosen sides (the reported block-mean VQ draft; E44_BMU formats)
  PxBlockMuQuant   BlockMuQuant + registration of the K context for attend_px (e11px cb8q8)
  px_quantizer     decode with e4m3-rounded codebooks (e11px cb8 / cb8q8; fp8_cb)
  ClusQuant        cluster summary context (k-means of the post-RoPE K per (layer, kv-head); E44_CLUS)
  kivi_fake        KIVI-like scalar fake quant (K per channel over token groups, V per token over channel groups)
Moved unchanged from experiments/25_kvtau/kvtau_common.py (KVQuant), experiments/44_vq_pos/bmu_tau.py (BlockMuQuant,
kmeans, ClusQuant, fp8_cb, px_quantizer, PxBlockMuQuant) and experiments/26_magicvq/mv_common.py (kivi_fake,
BF16_TOKEN_BYTES), restructure step 2c; the old modules re-export these names.
"""
from __future__ import annotations

import math

import torch

from specrq.vq.codec import quant_levels
from specrq.vq.norm import block_means, block_sds

from .attend import PXQ

BF16_TOKEN_BYTES = 32 * 2 * 8 * 128 * 2  # Llama-3.1-8B: layers x (K, V) x kv-heads x head-dim x 2 B


class KVQuant:
    """cb[l][kv] = list over stages of fp32 [H, C_s, d] on device."""

    def __init__(self, path, dev="cuda:0"):
        st = torch.load(path)
        self.d, self.layout, self.sizes = st["d"], st["layout"], st["sizes"]
        self.per_pos = bool(st.get("per_pos", False))
        self.cb = [[[c.to(dev).float() for c in st["cb"][l][kv]] for kv in range(2)] for l in range(len(st["cb"]))]
        self.S = len(self.sizes)
        self.meta = {k: v for k, v in st.items() if k != "cb"}
        self.mu = self.sd = None
        if st.get("mu") is not None:  # static per-channel standardization (calib_kv.py --chnorm)
            self.mu = [[t.to(dev).float() for t in x] for x in st["mu"]]
            self.sd = [[t.to(dev).float() for t in x] for x in st["sd"]]
        self.keep_first = 0  # positions < keep_first stay bf16 (attention-sink option; 0 = quantize every token)
        # opt-in (12-01 per-layer allocation, experiments/50_vq_cbspace/mix_cb.py): st["d_layer"] = sub-vector length per
        # layer (codebooks of different d per layer); absent = st["d"] for every layer (default path unchanged)
        self.d_layer = st.get("d_layer")

    def quant_pos(self, l, kv, x, levels, p0):
        """quant() with the keep_first exception; x [B, T, H, D] covers absolute positions p0 .. p0 + T - 1."""
        out = self.quant(l, kv, x, levels)
        n = min(self.keep_first - p0, x.shape[1])
        if n > 0:
            for lv in out:
                out[lv][:, :n] = x[:, :n]
        return out

    @torch.no_grad()
    def quant(self, l, kv, x, levels):
        """x [B, T, H, 128] (pre-RoPE K or V, any float dtype) -> {level: recon same shape/dtype}; level <= S stages."""
        d = self.d if self.d_layer is None else self.d_layer[l]
        mu, sd = (None, None) if self.mu is None else (self.mu[l][kv], self.sd[l][kv])
        return quant_levels(x, self.cb[l][kv], d, self.layout, levels, mu, sd, self.per_pos)


class BlockMuQuant:
    """wraps a kvtau KVQuant ('p' format, chnorm): block means (and with sd=True block sds) replace the global
    mean (and sd) of the channel standardisation on the chosen sides."""

    def __init__(self, base, N, sides, sd=False):
        self.base, self.N, self.sides, self.sd = base, N, set(sides), sd
        assert base.mu is not None, "block-mean centering needs a chnorm codebook"

    def __getattr__(self, k):
        return getattr(self.base, k)

    @property
    def keep_first(self):
        return self.base.keep_first

    @keep_first.setter
    def keep_first(self, v):  # lb_tau / tau_eval set kvqs[fmt].keep_first = SINKS: must reach the wrapped quantizer
        self.base.keep_first = v

    def quant_pos(self, l, kv, x, levels, p0):
        if ("K" if kv == 0 else "V") not in self.sides:
            return self.base.quant_pos(l, kv, x, levels, p0)
        xf = x.float()
        kf = self.base.keep_first
        mb = block_means(xf, self.N, p0, kf)
        mg = self.base.mu[l][kv]
        if not self.sd:
            out = self.base.quant_pos(l, kv, (xf - mb + mg).to(x.dtype), levels, p0)
            # (x' - mg) / sd = (x - mb) / sd is what the codebook sees; decode y' = rec * sd + mg -> y = y' - mg + mb.
            # keep_first rows of out are x' itself -> x' - mg + mb = x (exact sinks preserved).
            return {lv: (y.float() - mg + mb).to(y.dtype) for lv, y in out.items()}
        # block-normalised: x' = (x - mb) / sb * sg + mg, so the codebook sees (x - mb) / sb; y = (y' - mg) / sg * sb + mb.
        # x' is kept fp32 here (a bf16 round trip of x' would add error the kernel does not have: it stores codes only).
        sg = self.base.sd[l][kv]
        sb = block_sds(xf, mb, self.N, p0, kf)
        xp = (xf - mb) / sb * sg + mg
        out = self.base.quant_pos(l, kv, xp, levels, p0)
        res = {}
        for lv, y in out.items():
            yy = (y.float() - mg) / sg * sb + mb
            yy[:, :max(kf - p0, 0)] = xf[:, :max(kf - p0, 0)]  # sinks exact
            res[lv] = yy.to(x.dtype)
        return res

    def quant(self, l, kv, x, levels):
        raise AssertionError("BlockMuQuant: in-round encode (R = 0 drafts) is not supported; use +r<R> drafts")


def kmeans(X, K, iters=10, seed=0):
    """X [N, D] fp32 (any device) -> centroids [K, D], assignment [N] (Lloyd, init = random distinct points, empty
    clusters re-seeded with random points). N <= K: every point is its own centroid (exact)."""
    N = X.shape[0]
    if N <= K:
        return X.clone(), torch.arange(N, device=X.device)
    g = torch.Generator(device="cpu").manual_seed(seed)
    C = X[torch.randperm(N, generator=g)[:K].to(X.device)].clone()

    def assign(C):
        cn = (C * C).sum(-1)
        a = torch.empty(N, dtype=torch.long, device=X.device)
        for i in range(0, N, 8192):
            a[i:i + 8192] = (cn[None] - 2 * X[i:i + 8192] @ C.t()).argmin(-1)
        return a
    for _ in range(iters):
        a = assign(C)
        cnt = torch.bincount(a, minlength=K)
        S = torch.zeros_like(C).index_add_(0, a, X)
        C = S / cnt.clamp(min=1)[:, None].to(X.dtype)
        empty = (cnt == 0).nonzero().flatten()
        if empty.numel():
            C[empty] = X[torch.randint(0, N, (empty.numel(),), generator=g).to(X.device)]
    return C, assign(C)


class ClusQuant:
    """'cluster summary' draft context (format clus<K>): per (layer, kv-head) the post-RoPE K of positions >= keep_first
    are k-means clustered into K clusters (fit on this sequence's own keys); every token's K is replaced by its centroid
    and its V by the mean V of its cluster. Attention over the replaced tokens is EXACTLY the count-weighted attention
    over K virtual tokens (key = centroid, value = cluster-mean V, logit bias log n_c), i.e. a draft whose attention
    cost and memory equal a K-token SnapKV cache (no per-token work, independent of the context length) while every
    token contributes to the summary. quant_pos(K) must precede quant_pos(V) of the same layer (tau_eval order).
    Caveats of this fake-quant: clusters are fit once over all encoded positions (incl. the <= gen teacher-forced
    tokens and the per-query exact window, which a real cache would add later / keep out); 10 Lloyd iterations."""

    def __init__(self, K, iters=10):
        self.K, self.iters, self.keep_first, self._a = K, iters, 0, {}
        self.sizes, self.d, self.mu, self.S = [K], 128, None, 1

    def bits_k(self):  # cluster id per token-head (log2 K / 128 per element); the K-entry summary is not counted
        return math.log2(self.K) / 128

    bits_v = bits_k

    @torch.no_grad()
    def quant_pos(self, l, kv, x, levels, p0):
        assert x.shape[0] == 1 and p0 == 0, "clus: whole-context encode only"
        xf = x[0].float()
        T, H, D = xf.shape
        n0 = min(self.keep_first, T)
        y = xf.clone()
        if kv == 0:
            self._a[l] = []
            for h in range(H):
                C, a = kmeans(xf[n0:, h].contiguous(), self.K, self.iters, seed=1000 * l + h)
                y[n0:, h] = C[a]
                self._a[l].append(a)
        else:
            assert l in self._a and self._a[l][0].shape[0] == T - n0, "clus: V before K or length mismatch"
            for h in range(H):
                a = self._a[l][h]
                cnt = torch.bincount(a, minlength=self.K).clamp(min=1)[:, None].float()
                M = torch.zeros(self.K, D, device=xf.device).index_add_(0, a, xf[n0:, h]) / cnt
                y[n0:, h] = M[a]
            del self._a[l]
        y = y.to(x.dtype)[None]
        return {lv: y for lv in levels}

    def cb_bytes(self):  # lb_tau kv_tokens_equiv: the K-entry summary (key centroid + mean value, bf16) = K tokens
        return self.K * BF16_TOKEN_BYTES

    def quant(self, l, kv, x, levels):
        raise AssertionError("ClusQuant: in-round encode (R = 0 drafts) is not supported; use +r<R> drafts")


def fp8_cb(cbs):
    """list over stages of [H, C, d] fp32 -> e4m3-rounded copies, one power-of-two scale per head over all stages"""
    am = torch.stack([c.abs().amax((1, 2)) for c in cbs]).amax(0).clamp(min=1e-30)
    sc = torch.exp2(torch.ceil(torch.log2(am)) - 4)[:, None, None]
    return [(c / sc).to(torch.float8_e4m3fn).float() * sc for c in cbs]


def px_quantizer(q):
    """KVQuant q -> decode with e4m3-rounded codebooks (q.cb8), encode with q.cb (KVQuant.quant = specrq.vq quant_levels,
    with decode_cbs = q.cb8)"""
    import types
    q.cb8 = [[fp8_cb(q.cb[l][kv]) for kv in range(2)] for l in range(len(q.cb))]
    q.cb8_err = [[float(sum(((a - b) ** 2).sum() for a, b in zip(q.cb8[l][kv], q.cb[l][kv])).sqrt() /
                        sum((b ** 2).sum() for b in q.cb[l][kv]).sqrt()) for kv in range(2)] for l in range(len(q.cb))]

    @torch.no_grad()
    def quant(self, l, kv, x, levels):
        # the only change to KVQuant.quant: decode with the e4m3 tables (encode with q.cb; d = self.d, no d_layer)
        mu, sd = (None, None) if self.mu is None else (self.mu[l][kv], self.sd[l][kv])
        return quant_levels(x, self.cb[l][kv], self.d, self.layout, levels, mu, sd, self.per_pos,
                            decode_cbs=self.cb8[l][kv])
    q.quant = types.MethodType(quant, q)
    return q


class PxBlockMuQuant(BlockMuQuant):
    """cb8q8: BlockMuQuant + registration of the K context tensors (block means, sd) for the patched attend"""

    def quant_pos(self, l, kv, x, levels, p0):
        out = super().quant_pos(l, kv, x, levels, p0)
        if kv == 0 and "K" in self.sides:
            import weakref
            assert p0 == 0 and x.shape[0] == 1 and not self.sd, "cb8q8: whole-context mean-only encode"
            mb = block_means(x.float(), self.N, p0, self.base.keep_first)[0, ::self.N]  # [nb, H, D]
            info = dict(mbt=mb.permute(1, 2, 0).contiguous(), N=self.N, kf=self.base.keep_first,
                        sd=self.base.sd[l][0].float())
            PXQ[:] = [e for e in PXQ if e[0]() is not None]
            for y in out.values():
                PXQ.append((weakref.ref(y), info))
        return out


def kivi_fake(x, bits, kv, group=128):
    """x [T, H, D] fp32 pre-RoPE K (kv=0) or V (kv=1) -> recon. K: per-channel over groups of `group` consecutive
    tokens; V: per-token over groups of `group` channels (KIVI: asymmetric, fp16 scale / zero per group)."""
    T, H, D = x.shape
    L = 2 ** bits - 1
    if kv == 0:
        pad = (-T) % group
        xp = torch.cat([x, x[-1:].expand(pad, H, D)]) if pad else x
        g = xp.view(-1, group, H, D)
        lo, hi = g.amin(1, keepdim=True), g.amax(1, keepdim=True)
        s = ((hi - lo) / L).clamp(min=1e-6)
        r = (torch.round((g - lo) / s).clamp(0, L) * s + lo).view(-1, H, D)[:T]
        return r
    xg = x.unflatten(-1, (D // group, group))
    lo, hi = xg.amin(-1, keepdim=True), xg.amax(-1, keepdim=True)
    s = ((hi - lo) / L).clamp(min=1e-6)
    return (torch.round((xg - lo) / s).clamp(0, L) * s + lo).flatten(-2)
