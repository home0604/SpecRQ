"""E7 long context: tau of VQ drafts with BLOCK-MEAN K (and optionally V) centering, fake-quant (no kernel change).

Diagnosis (pos_shift.py): the post-RoPE K codebooks were trained at positions <= 32k; at 64k-128k the slowly rotating
RoPE channels (wavelength >= 8k) take angles never seen and the attention-output error grows (layer 14: x1.6 at 114k).
Fix tested here: per block of N positions (and per kv-head and channel) the block's mean of K replaces the stored global
mean mu in the channel standardisation, i.e. code (x - m_b) / sd with the SAME codebook and decode y * sd + m_b.
The kernel cost is one q . m_b per (query, block) (score) and one sum of p over the block times m_b for V (output); not
implemented in any kernel yet - this script only measures tau.

Block means come from the context the draft encodes (tau_eval / lb_tau encode positions [0, Tt) once per layer; the
last block may include the <= gen teacher-forced generated tokens - a real decode freezes the prefill mean). Sinks
(keep_first) stay exact. Only drafts with an exact recent window (+r<R>, R > 0) are supported: their in-round tokens are
bf16, so quant() (the in-round encoder, global mean) is never called for them (asserted).

Format grammar: env E44_BMU="<tag>:<N>:<sides>[:s] ..." registers format 'p<tag>b<N><sides lower>' (e.g. e2enkl_w10:4096:K ->
'pe2enkl_w10b4096k'; sides K, V or KV; ':s' = block-NORMALISED, block mean AND block sd per channel replace the
global ones, format suffix 's', e.g. e2enkl_w10:128:KV:s -> 'pe2enkl_w10b128kvs'; side info = 2 bf16 per channel per
block = 32 / N bit/elem, i.e. 2.25 bit/elem at N = 128 with the 2-stage codebook, as KIVI-2 g128) on the codebook cb_d8K256x2_post_cn_<tag>.pt (else cb_<tag>.pt, e.g. tag km_P12 from 50_vq_cbspace/export_cb.py). Draft names as usual:
vqpe2enkl_w10b4096kL2+r128@w4. Runs on top of v12_w4 (INT4 draft weights '@w4', V12_TAGS for the plain formats).
E44_CLUS="1024 4096": cluster-summary formats clus<K> (ClusQuant; draft names vqclus4096L1+r128@w4, or the SnapKV hybrid
  hyb2048clus2048L1 = SnapKV-selected 2048 tokens bf16 + every other token summarised by 2048 clusters).
E44_KIVI_POST=1: KIVI drafts (kivi<b>g<g>+r<R>) quantize post-RoPE K, as KIVI / our kivi_attn kernel store it.
E11_PX="<tag>:<N>:<sides>:<mode> ..." (opt-in, e11px; precision emulation of the C1 Level 4 kernel axes, vqgen_l4.cuh CB8):
  registers format 'p<tag>b<N><sides lower><mode>' = the block-mean format of E44_BMU (same codebook, same codes) with
  mode cb8: the DECODE codebook rounded to e4m3 with one power-of-two scale per (layer, side, kv-head) over all stages,
    2^(ceil(log2 amax) - 4) (the kernel's CB8 tables; encoding still uses the unrounded codebook, as the kernel's codes);
  mode cb8q8: cb8, and in the QK^T codebook term u = q sd_K in e4m3 with a per-(query, q-head) scale amax / 448 (CB8 2):
    score = q~ . K_vq + (q - q~) . m_b on coded positions (q~ = e4m3(u) / sd_K; the block-mean term and the exact sinks /
    recent window keep the exact q), via a patched tau_eval.attend.
  ACC16 (f16 P . V accumulation) is not emulated. Draft names: vqph4o4b128kvcb8L1+r128 etc.
Tasks: lb_tau task names, plus 'e2e:<name>' = prompts from <OUTROOT>/e2e_real/prompts_<name>_ctx<ctx>.json.
Usage: E44_BMU="e2enkl_w10:4096:K e2enkl_w10:4096:KV" V12_TAGS="e2enkl_w10" V12_WSRC="w4=<int4 dense safetensors>" \
       python experiments/44_vq_pos/bmu_tau.py lb_tau.py --ctx 131072 --tasks syn_quote --drafts \
       vqpe2enkl_w10L2+r128@w4 vqpe2enkl_w10b4096kL2+r128@w4 ...
       python experiments/44_vq_pos/bmu_tau.py --selftest   (CPU identity / round-trip checks)
"""
import math
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
MV = os.path.join(HERE, "..", "26_magicvq")
sys.path.insert(0, MV)
sys.path.append(os.path.abspath(os.path.join(HERE, "..", "..")))  # repo root
from specrq import paths as SP  # noqa: E402  (configs/defaults.toml [paths])


def block_means(x, N, p0=0, skip=0):
    """x [B, T, H, D] covering positions p0 .. p0+T-1 -> per-position mean of its block (blocks [kN, (k+1)N)); positions
    < skip (exact sinks) are left out of the means."""
    B, T, H, D = x.shape
    out = torch.empty_like(x)
    k0 = p0 // N
    for k in range(k0, (p0 + T - 1) // N + 1):
        a, b = max(k * N - p0, 0), min((k + 1) * N - p0, T)
        a2 = min(max(a, skip - p0), b - 1)
        out[:, a:b] = x[:, a2:b].mean(1, keepdim=True)
    return out


def block_sds(x, mb, N, p0=0, skip=0, floor=1e-3):
    """per-position sd of its block (same blocks / sink exclusion as block_means; mb = block_means(x, ...)), floored."""
    B, T, H, D = x.shape
    out = torch.empty_like(x)
    for k in range(p0 // N, (p0 + T - 1) // N + 1):
        a, b = max(k * N - p0, 0), min((k + 1) * N - p0, T)
        a2 = min(max(a, skip - p0), b - 1)
        out[:, a:b] = ((x[:, a2:b] - mb[:, a2:a2 + 1]) ** 2).mean(1, keepdim=True).sqrt().clamp(min=floor)
    return out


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
        import mv_common
        return self.K * mv_common.BF16_TOKEN_BYTES

    def quant(self, l, kv, x, levels):
        raise AssertionError("ClusQuant: in-round encode (R = 0 drafts) is not supported; use +r<R> drafts")


def patch_kivi_post():
    """E44_KIVI_POST=1: KIVI drafts quantize POST-RoPE K (as KIVI and our kivi_attn kernel store it) instead of tau_eval's
    pre-RoPE K. tf_pass calls kivi_fake(Kpre, b, 0, g) and then rotates the result; the replacement rotates Kpre with the
    run's own RoPE table (captured from M.cos_sin), quantizes, and rotates back (exact inverse up to fp32 rounding), so
    tf_pass's rotation yields the quantized post-RoPE K. V (kv = 1) unchanged."""
    import tau_eval as TE
    base_cs, base_kf, cap = TE.M.cos_sin, TE.kivi_fake, {}

    def cos_sin(self, pos):
        c, s = base_cs(self, pos)
        if pos.numel() and int(pos[0]) == 0 and ("c" not in cap or c.shape[1] > cap["c"].shape[0]):
            cap["c"], cap["s"] = c[0], s[0]
        return c, s

    def kivi_fake(x, bits, kv, group=128):
        if kv != 0:
            return base_kf(x, bits, kv, group)
        T = x.shape[0]
        c, s = cap["c"][:T], cap["s"][:T]
        return TE.rp(base_kf(TE.rp(x, c, s), bits, kv, group), c, -s)
    TE.M.cos_sin = cos_sin
    TE.kivi_fake = kivi_fake  # tf_pass (also v12_w4's re-exec'd copy, which runs in TE.__dict__) resolves this global
    print("[bmu] KIVI drafts quantize post-RoPE K", flush=True)


PXQ = []  # cb8q8: (weakref to a VQ K context tensor, info) registered by PxBlockMuQuant.quant_pos


def fp8_cb(cbs):
    """list over stages of [H, C, d] fp32 -> e4m3-rounded copies, one power-of-two scale per head over all stages"""
    am = torch.stack([c.abs().amax((1, 2)) for c in cbs]).amax(0).clamp(min=1e-30)
    sc = torch.exp2(torch.ceil(torch.log2(am)) - 4)[:, None, None]
    return [(c / sc).to(torch.float8_e4m3fn).float() * sc for c in cbs]


def px_quantizer(q):
    """KVQuant q -> decode with e4m3-rounded codebooks (q.cb8), encode with q.cb (copy of KVQuant.quant, one change)"""
    import types
    sys.path.insert(0, os.path.join(MV, "..", "25_kvtau"))
    from kvtau_common import encode_stages, gather_cb, to_layout, from_layout
    q.cb8 = [[fp8_cb(q.cb[l][kv]) for kv in range(2)] for l in range(len(q.cb))]
    q.cb8_err = [[float(sum(((a - b) ** 2).sum() for a, b in zip(q.cb8[l][kv], q.cb[l][kv])).sqrt() /
                        sum((b ** 2).sum() for b in q.cb[l][kv]).sqrt()) for kv in range(2)] for l in range(len(q.cb))]

    @torch.no_grad()
    def quant(self, l, kv, x, levels):
        B, T, H, D = x.shape
        d = self.d
        xf = x.float()
        if self.mu is not None:
            xf = (xf - self.mu[l][kv]) / self.sd[l][kv]
        xl = to_layout(xf, self.layout).reshape(B * T, H, D // d, d)
        if self.per_pos:
            xl = xl.permute(1, 2, 0, 3).reshape(H * (D // d), B * T, d)
        else:
            xl = xl.permute(1, 0, 2, 3).reshape(H, -1, d)
        nmax = max(levels)
        codes = encode_stages(xl, self.cb[l][kv][:nmax])
        out, acc = {}, torch.zeros_like(xl)
        for s in range(nmax):
            acc = acc + gather_cb(self.cb8[l][kv][s], codes[s])  # the only change: decode with the e4m3 tables
            if s + 1 in levels:
                if self.per_pos:
                    y = acc.reshape(H, D // d, B * T, d).permute(2, 0, 1, 3).reshape(B, T, H, D)
                else:
                    y = acc.reshape(H, B * T, D // d, d).permute(1, 0, 2, 3).reshape(B, T, H, D)
                y = from_layout(y, self.layout)
                if self.mu is not None:
                    y = y * self.sd[l][kv] + self.mu[l][kv]
                out[s + 1] = y.to(x.dtype)
        return out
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


def px_info(Kpart):
    b = Kpart._base if Kpart._base is not None else Kpart
    for wr, info in PXQ:
        if wr() is b:
            return info
    return None


def patch_px_attend():
    """tau_eval.attend with the cb8q8 codebook-term q rounding on registered VQ context parts (else unchanged)"""
    import tau_eval as TE
    base_attend = TE.attend

    def attend(q, parts, extra=None, qchunk=64):
        infos = [px_info(p[0]) for p in parts]
        if all(i is None for i in infos):
            return base_attend(q, parts, extra, qchunk)
        Nq, H, D = q.shape
        Hkv = parts[0][0].shape[1]
        Gq = H // Hkv
        out = torch.empty_like(q)
        if any(len(p) > 3 for p in parts):
            qchunk = min(qchunk, 16)
        Kt = [p[0].permute(1, 2, 0) for p in parts]
        Vt = [p[1].permute(1, 0, 2) for p in parts]
        hv = lambda x, n: x.view(n, Hkv, Gq, D).permute(1, 2, 0, 3).reshape(Hkv, Gq * n, D)  # noqa: E731
        for i0 in range(0, Nq, qchunk):
            i1 = min(Nq, i0 + qchunk)
            n = i1 - i0
            qq = hv(q[i0:i1], n)
            ss = []
            for part, kt, info in zip(parts, Kt, infos):
                mf = part[2]
                if info is None:
                    s = torch.bmm(qq, kt).view(Hkv, Gq, n, -1)
                else:
                    sdh = info["sd"].repeat_interleave(Gq, 0)  # [H, D]
                    u = q[i0:i1] * sdh
                    sc = (u.abs().amax(-1, keepdim=True) / 448.0).clamp(min=1e-30)
                    qt = (u / sc).to(torch.float8_e4m3fn).float() * sc / sdh
                    qqt, dq = hv(qt, n), hv(q[i0:i1] - qt, n)
                    Tk = kt.shape[-1]
                    s = torch.bmm(qqt, kt)
                    corr = torch.bmm(dq, info["mbt"]).repeat_interleave(info["N"], -1)[..., :Tk]
                    kf = min(info["kf"], Tk)
                    if kf:
                        corr[..., :kf] = torch.bmm(dq, kt[..., :kf])  # exact sinks: q~ K + (q - q~) K = q K
                    s = (s + corr).view(Hkv, Gq, n, -1)
                s.masked_fill_(~mf(i0, i1)[None, None], float("-inf"))
                if len(part) > 3 and part[3] < s.shape[-1]:
                    thr = s.topk(part[3], -1).values[..., -1:]
                    s.masked_fill_(s < thr, float("-inf"))
                ss.append(s)
            if extra is not None:
                Ke, Ve, valid = extra
                ke = Ke[:, i0:i1].permute(2, 1, 0, 3)
                se = torch.einsum("hgnd,hnmd->hgnm", qq.view(Hkv, Gq, n, D), ke)
                se.masked_fill_(~valid[:, i0:i1].t()[None, None], float("-inf"))
                ss.append(se)
            mx = torch.stack([s.amax(-1) for s in ss], -1).amax(-1, keepdim=True)
            ps = [torch.exp(s - mx) for s in ss]
            den = sum(p.sum(-1, keepdim=True) for p in ps)
            o = 0
            for p, vt in zip(ps[:len(parts)], Vt):
                o = o + torch.bmm(p.view(Hkv, Gq * n, -1), vt).view(Hkv, Gq, n, D)
            if extra is not None:
                ve = Ve[:, i0:i1].permute(2, 1, 0, 3)
                o = o + torch.einsum("hgnm,hnmd->hgnd", ps[-1], ve)
            o = o / den
            out[i0:i1] = o.permute(2, 0, 1, 3).reshape(n, H, D)
        return out
    TE.attend = attend
    print("[bmu] e11px: tau_eval.attend patched (cb8q8)", flush=True)


def patch():
    import mv_common
    reg = {}
    for item in os.environ.get("E44_BMU", "").split():
        tag, N, sides, *opt = item.split(":")
        assert sides in ("K", "V", "KV") and opt in ([], ["s"]), item
        path = os.path.join(mv_common.OUTROOT, "cb", f"cb_d8K256x2_post_cn_{tag}.pt")
        if not os.path.exists(path):  # C1 k-means codebooks of other shapes (experiments/50_vq_cbspace/export_cb.py)
            path = os.path.join(mv_common.OUTROOT, "cb", f"cb_{tag}.pt")
        assert os.path.exists(path), path
        fmt = f"p{tag}b{int(N)}{sides.lower()}{'s' if opt else ''}"
        mv_common.CB[fmt] = path
        mv_common.POST.add(fmt)
        reg[fmt] = (int(N), sides, bool(opt))
    px = {}
    for item in os.environ.get("E11_PX", "").split():  # e11px precision emulation formats (opt-in)
        tag, N, sides, mode = item.split(":")
        assert sides in ("K", "V", "KV") and mode in ("cb8", "cb8q8"), item
        path = os.path.join(mv_common.OUTROOT, "cb", f"cb_d8K256x2_post_cn_{tag}.pt")
        if not os.path.exists(path):
            path = os.path.join(mv_common.OUTROOT, "cb", f"cb_{tag}.pt")
        assert os.path.exists(path), path
        fmt = f"p{tag}b{int(N)}{sides.lower()}{mode}"
        mv_common.CB[fmt] = path
        mv_common.POST.add(fmt)
        reg[fmt] = (int(N), sides, False)
        px[fmt] = mode
    clus = {}
    for k in os.environ.get("E44_CLUS", "").split():  # cluster-summary formats clus<K>
        fmt = f"clus{int(k)}"
        mv_common.POST.add(fmt)
        clus[fmt] = int(k)
    base_make = mv_common.make_quant

    def make_quant(fmt):
        if fmt in clus:
            return ClusQuant(clus[fmt])
        q = base_make(fmt)
        if fmt in px:
            q = px_quantizer(q)
            print(f"[bmu] e11px {fmt}: e4m3 decode codebook, rel rms error per (layer, side) "
                  f"min {min(min(e) for e in q.cb8_err):.4f} max {max(max(e) for e in q.cb8_err):.4f}", flush=True)
            return (PxBlockMuQuant if px[fmt] == "cb8q8" else BlockMuQuant)(q, *reg[fmt])
        return BlockMuQuant(q, *reg[fmt]) if fmt in reg else q
    mv_common.make_quant = make_quant  # before lb_tau / tau_eval do 'from mv_common import make_quant'
    base_specs = mv_common.draft_specs

    def draft_specs(names):
        out = base_specs(names)
        for n, s in out.items():
            if s.get("fmt") in reg or s.get("fmt") in clus:  # hyb keeps in-round tokens bf16 too (never calls quant())
                assert (s["kind"] == "vq" and s["R"] > 0) or s["kind"] == "hyb", (n, "block-mean / cluster formats need an exact recent window +r<R> (or hyb)")
        return out
    mv_common.draft_specs = draft_specs
    # task 'e2e:<name>' = the e2e_real prompt file <OUTROOT>/e2e_real/prompts_<name>_ctx<ctx>.json (same prompts as the
    # H200 e2e runs: syn_quote / pg19 / ruler_* at 131072, which the lb_tasks haystack builder cannot produce)
    import json
    import lb_tasks
    base_lb = lb_tasks.lb_prompts

    def lb_prompts(tok, task, ctx, n_cand, min_frac):
        if not task.startswith("e2e:"):
            return base_lb(tok, task, ctx, n_cand, min_frac)
        path = os.path.join(mv_common.OUTROOT, "e2e_real", f"prompts_{task[4:]}_ctx{ctx}.json")
        recs = json.load(open(path))
        assert all(len(r["ids"]) + 256 + 8 <= ctx + 264 for r in recs), path
        return [{"id": r["id"], "ids": r["ids"], "P_file": r.get("P"), "src": path} for r in recs][:n_cand]
    lb_tasks.lb_prompts = lb_prompts  # before lb_tau does 'from lb_tasks import lb_prompts'
    if os.environ.get("E44_KIVI_POST") == "1":
        patch_kivi_post()
    if "cb8q8" in px.values():
        patch_px_attend()
    print("[bmu] formats", reg, "cluster formats", clus, flush=True)
    return reg


def selftest():
    """CPU: (1) one block containing everything with the block mean forced to the global mean == base bit for bit;
    (2) a constant per-block offset added to x is removed exactly by the centering (same codes, recon shifts by it);
    (3) sinks exact."""
    sys.path.insert(0, os.path.join(MV, "..", "25_kvtau"))
    from kvtau_common import KVQuant
    path = SP.get("cb_e2e")
    base = KVQuant(path, dev="cpu")
    l, kv = 14, 0
    g = torch.Generator().manual_seed(0)
    T, H, D = 3000, base.mu[l][kv].shape[0], 128
    x = base.mu[l][kv] + base.sd[l][kv] * torch.randn(1, T, H, D, generator=g)
    q = BlockMuQuant(base, 1024, "K")
    q.keep_first = 16  # as lb_tau / tau_eval set it (SINKS), through the wrapper
    assert base.keep_first == 16
    ref = base.quant_pos(l, kv, x, [1, 2], 0)
    # (1) subtract each block's own mean and add the global one: the wrapper then sees block mean == global mean
    xc = x - block_means(x, 1024, 0, 16) + base.mu[l][kv]
    got = q.quant_pos(l, kv, xc, [1, 2], 0)
    ref_c = base.quant_pos(l, kv, xc, [1, 2], 0)
    e1 = max((got[k] - ref_c[k]).abs().max().item() for k in got)
    # (2) offset per block: recon of x + c_b equals recon of x + c_b with the same residual codes
    c = torch.randn(1, 3, H, D, generator=g) * 3
    off = torch.cat([c[:, i:i + 1].expand(-1, min(1024, T - 1024 * i), -1, -1) for i in range(3)], 1)
    a = q.quant_pos(l, kv, x, [2], 0)[2]
    b = q.quant_pos(l, kv, x + off, [2], 0)[2]
    e2 = (b - a - off)[:, 16:].abs().max().item()
    e3 = (a[:, :16] - x[:, :16]).abs().max().item()
    print(f"selftest: (1) centred input vs base max|d| = {e1:.3e}; (2) per-block offset removed, max|d| = {e2:.3e}; "
          f"(3) sinks exact max|d| = {e3:.3e}; base vs wrapper on raw x differ by {(q.quant_pos(l, kv, x, [2], 0)[2] - ref[2]).abs().mean().item():.3e} (expected > 0)")
    assert e1 < 1e-4 and e2 < 1e-3 and e3 < 1e-5, (e1, e2, e3)
    print("selftest OK")


def selftest_clus():
    """CPU: (1) K >= #tokens -> exact; (2) attention over the replaced tokens == count-weighted attention over the K
    virtual tokens (centroid, cluster-mean V, + log n_c); (3) sinks exact; (4) V before K is refused."""
    g = torch.Generator().manual_seed(0)
    T, H, D = 3000, 2, 128
    x = torch.randn(1, T, H, D, generator=g)
    v = torch.randn(1, T, H, D, generator=g)
    q = ClusQuant(5000); q.keep_first = 16
    e1 = (q.quant_pos(0, 0, x, [1], 0)[1] - x).abs().max().item()
    q.quant_pos(0, 1, v, [1], 0)
    q = ClusQuant(64); q.keep_first = 16
    kh = q.quant_pos(3, 0, x, [1], 0)[1][0]
    a = q._a[3]
    vh = q.quant_pos(3, 1, v, [1], 0)[1][0]
    e2 = 0.0
    for h in range(H):
        qq = torch.randn(D, generator=g) / D ** 0.5
        p = torch.softmax(kh[16:, h] @ qq, 0)
        o_rep = p @ vh[16:, h]
        cnt = torch.bincount(a[h], minlength=64).float()
        C = torch.zeros(64, D).index_add_(0, a[h], kh[16:, h]) / cnt.clamp(min=1)[:, None]
        M = torch.zeros(64, D).index_add_(0, a[h], v[0, 16:, h]) / cnt.clamp(min=1)[:, None]
        keep = cnt > 0
        w = torch.softmax(C[keep] @ qq + cnt[keep].log(), 0)
        e2 = max(e2, (w @ M[keep] - o_rep).abs().max().item())
    e3 = max((kh[:16] - x[0, :16]).abs().max().item(), (vh[:16] - v[0, :16]).abs().max().item())
    try:
        ClusQuant(64).quant_pos(0, 1, v, [1], 0); e4 = False
    except AssertionError:
        e4 = True
    print(f"selftest_clus: (1) K >= T exact {e1:.1e}; (2) replaced-token attention vs virtual-token attention max|d| "
          f"{e2:.2e}; (3) sinks {e3:.1e}; (4) V-before-K refused {e4}")
    assert e1 == 0 and e2 < 1e-5 and e3 == 0 and e4
    print("selftest_clus OK")


def selftest_bnorm():
    """CPU, block-normalised (sd=True): (1) per-block affine x -> c_b + a_b * x (a_b > 0 per channel) gives the same
    codes, i.e. recon(c + a x) = c + a recon(x); (2) sinks exact; (3) a constant channel in a block (sd 0) stays finite;
    (4) sd=False path unchanged (equals BlockMuQuant without sd)."""
    sys.path.insert(0, os.path.join(MV, "..", "25_kvtau"))
    from kvtau_common import KVQuant
    base = KVQuant(SP.get("cb_e2e"), dev="cpu")
    l, kv, N = 14, 0, 128
    g = torch.Generator().manual_seed(1)
    T, H, D = 1000, base.mu[l][kv].shape[0], 128
    x = base.mu[l][kv] + base.sd[l][kv] * torch.randn(1, T, H, D, generator=g)
    q = BlockMuQuant(base, N, "K", sd=True); q.keep_first = 16
    nb = (T + N - 1) // N
    rep = lambda t: torch.cat([t[:, i:i + 1].expand(-1, min(N, T - N * i), -1, -1) for i in range(nb)], 1)
    c = rep(torch.randn(1, nb, H, D, generator=g) * 2)
    a = rep(torch.rand(1, nb, H, D, generator=g) * 3 + 0.2)
    r0 = q.quant_pos(l, kv, x, [1, 2], 0)
    r1 = q.quant_pos(l, kv, c + a * x, [1, 2], 0)
    e1 = max(((r1[k] - c - a * r0[k])[:, N:] / a[:, N:]).abs().max().item() for k in r0)  # first block holds sinks
    e2 = max((r0[k][:, :16] - x[:, :16]).abs().max().item() for k in r0)
    xc = x.clone(); xc[:, 200:300, 0, 5] = 1.7
    e3 = bool(torch.isfinite(q.quant_pos(l, kv, xc, [2], 0)[2]).all())
    qa, qb = BlockMuQuant(base, N, "K"), BlockMuQuant(base, N, "K", sd=False); qa.keep_first = qb.keep_first = 16
    e4 = (qa.quant_pos(l, kv, x, [2], 0)[2] - qb.quant_pos(l, kv, x, [2], 0)[2]).abs().max().item()
    err = lambda r: ((r[2] - x)[:, 16:] ** 2).mean().item() / ((x - base.mu[l][kv])[:, 16:] ** 2).mean().item()
    print(f"selftest_bnorm: (1) per-block affine invariance max|d|/a = {e1:.2e}; (2) sinks {e2:.1e}; (3) finite {e3}; "
          f"(4) sd=False == mean-only {e4:.1e}; rel MSE level 2 (gaussian x): global {err(base.quant_pos(l, kv, x, [2], 0)):.4f}, "
          f"block mean {err(qa.quant_pos(l, kv, x, [2], 0)):.4f}, block mean+sd {err(r0):.4f}")
    assert e1 < 1e-3 and e2 == 0 and e3 and e4 == 0, (e1, e2, e3, e4)
    print("selftest_bnorm OK")


def main():
    if sys.argv[1:] == ["--selftest"]:
        selftest_clus()
        selftest_bnorm()
        return selftest()
    patch()
    import v12_w4
    v12_w4.main()


if __name__ == "__main__":
    main()
