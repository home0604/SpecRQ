"""Draft views of the teacher-forced tau pass: draft name -> what that draft attends to (restructure step 2c).

Target = Llama-3.1-8B-Instruct, bf16 weights, bf16 full KV. A draft = the same model (or the '@<src>' weights, wsrc.py)
reading a compressed / selected KV. Round semantics (exact for greedy acceptance, teacher-forced along the target's greedy
path): draft step m (1..G) of a round that starts at position p queries position i = p + m - 1 and reads (a) the context,
positions j <= i - m = p - 1: the TARGET's KV in the draft's view (accepted tokens are re-encoded from the verified target
KV), and (b) its own KV for positions p .. i, computed by draft steps 1..m (VQ drafts with R = 0 encode their own new
tokens, every other draft keeps them bf16). fp32 scores / softmax / PV (attend.py) for target and drafts.

Draft names (old spec strings, unchanged; an optional '@<src>' weight-source suffix, wsrc.py):
  exact              all positions bf16                                        e2e backend ar / full / bf16
  topk<k>            oracle: exact attention restricted to the k largest scores per query head
  snapkv<B>          SnapKV set selected at the prefill (B - 32 tokens of [0, P - 32) per (layer, kv-head)) + every
                     position from p0 - 32 on (p0 = P, or the turn-1 prompt length in multi-turn) bf16    e2e snapkv<B>
  evict<B>           StreamingLLM / MagicDec: 16 sinks + the last B - 16 positions before each query (sliding)
                     e2e stream<B> differs on purpose: it keeps [P - B + 16, P) and appends every generated token
  vq<fmt>L<k>[+r<R>] every non-sink position fake-quantised with format fmt (k stages; K<a>V<b> per side, 0 = bf16), 16
                     sinks bf16, the R most recent positions before each query bf16      e2e vqpL<k>+r<R> (fmt 'p')
                     and vqp<tag>b128kvL1+r<R> (block-mean format p<tag>b128kv, register_block)
                     tau codes every position <= i - R (block means over whole blocks incl. not-yet-verified tokens);
                     e2e vqb codes a block only once it is complete and verified (attn/vqb.py "vs tau")
  kivi<b>[g<g>][+r<R>]  KIVI-like scalar baseline (pre-RoPE K, or post-RoPE with OPTS["kivi_post"]); 16 sinks bf16
                     (spec key "post" overrides the option: the e2e backend kvq<b>g<G>+r<R> maps to post-RoPE kivi)
  hyb<B><fmt>L<k>    SnapKV set and window bf16, every other position VQ-k        e2e hyb<B>p[L<k>]
  {"kind": "fp8kv", "scale": "cal" | "one", "R": R}   (no tau name; the spec of e2e fp8kv[s1][+r<R>], specrq/attn/fp8kv.py)
                     every position e4m3 fake-quantised (bf16-rounded K / V, per (layer, kv-head, channel) scale absmax of
                     the prompt positions / 448, or 1.0); R = 0: the draft's own in-round K / V e4m3 too; R > 0: 16 sinks
                     and the R most recent positions bf16 (as vq..+r<R>)
Formats: CB (codebook files of the base formats; mv_common.CB is this dict), POST (formats whose K codes are post-RoPE),
register_tag (V12_TAGS), register_block / register_px / register_clus (E44_BMU / E11_PX / E44_CLUS), FACTORIES (external
quantizers, e.g. CommVQ 'cv' / GSRQ 'g' registered by experiments/26_magicvq/mv_common.py).

A view (View subclass, one per kind) gives:
  group                  key of a context shared by drafts of one layer (VQ format, KIVI setting) or None
  own_kv(lc, ks, ksr, vs)   the draft's own in-round K (pre / post-RoPE) and V as it stores them
  reference_kv(lc, ctx)  -> parts(m): the list of (K, V, mask[, topk]) attention parts of draft step m over the context
                         (dequantised K / V, a selected set, or the target KV itself; lc = the layer's LayerCtx)
A new kind: subclass View, register_view(kind, cls), and (for a group context) CONTEXTS[group key[0]] = fn(key, lc, views).
An e2e attention backend is measured by tau through its reference_kv(name) classmethod (specrq/attn/base.py): it returns
the tau draft name (or a spec dict of a registered kind) of its config; draft_specs falls back to it for names that are
not tau names (stream512, ar, hyb512p, ...) or whose VQ format is not registered (vqp<tag>b128kvL1+r<R>).
"""
from __future__ import annotations

import os
import re

import torch

from specrq import paths as SP
from specrq.vq import format as VF

from . import wsrc
from .attend import attend, attend_px
from .model import rope, rp
from .quant import BF16_TOKEN_BYTES, BlockMuQuant, ClusQuant, KVQuant, PxBlockMuQuant, kivi_fake, px_quantizer

SINKS = 16

# ------------------------------------------------------------------------------------------------------------ formats
_OUT = SP.get("outroot")
CB = {  # format -> codebook file (bf16-weight KV, pile-val, chnorm, greedy RQ)
    "a": os.path.join(SP.get("kvtau_cb"), "cb_a_d8K256x2_cn_greedy.pt"),   # d8 K256 x 2 : 1 bit / stage
    "c": os.path.join(SP.get("kvtau_cb"), "cb_c_d8K16x4_cn_greedy.pt"),    # d8 K16 x 4  : 0.5 bit / stage
    "e": os.path.join(_OUT, "cb", "cb_d16K256x2_cn_greedy.pt"),             # d16 K256 x 2: 0.5 bit / stage
    "p": os.path.join(_OUT, "cb", "cb_d8K256x2_post_cn_greedy.pt"),         # POST-RoPE K (HF layout) d8 K256 x 2
    "q": os.path.join(_OUT, "cb", "cb_d16K256x2_post_cn_greedy.pt"),        # POST-RoPE K (HF layout) d16 K256 x 2
}
POST = {"p", "q"}
for _t in ("t1", "t1w", "t2", "t2w", "t1x", "t1wx", "t2x", "t2wx", "t2mw", "t12w", "t12w_v2lag3", "t12w_v2w03", "t12w_v2w10", "t12w_v2fz"):  # v6 (v7: t2mw = MSE-loss control; v8: t12w = nested L1+L2 loss; v9: t12w_v2* nested retry): 'p' format, draft-trained (rqd_train.py)
    CB["p" + _t] = os.path.join(_OUT, "cb", f"cb_d8K256x2_post_cn_{_t}.pt")
    POST.add("p" + _t)
CB["g8"] = os.path.join(_OUT, "cb", "gsrq_D8C256S2.pt")    # GSRQ (VQLLM port) D8 C256 x 2: 1 bit / stage
CB["g16"] = os.path.join(_OUT, "cb", "gsrq_D16C256S2.pt")  # GSRQ D16 C256 x 2: 0.5 bit / stage
for _t, _f in (("gv8", "gsrq_D8C256S2_vn"), ("gv16", "gsrq_D16C256S2_vn"), ("gk8", "gsrq_D8C256S2_kl"),
               ("gk16", "gsrq_D16C256S2_kl"), ("gkv8", "gsrq_D8C256S2_vn_kl"), ("gkv16", "gsrq_D16C256S2_vn_kl")):
    CB[_t] = os.path.join(_OUT, "cb", _f + ".pt")  # vn: V per-token gain; kl: attention-aware trained

BLOCK = {}  # block-mean format -> (N, sides, sd)  (E44_BMU; the e11px formats too)
PX = {}     # e11px format -> mode (cb8 / cb8q8)
CLUS = {}   # cluster-summary format -> K
OPTS = {"kivi_post": False}  # E44_KIVI_POST: KIVI drafts quantise post-RoPE K
FACTORIES = []  # (format prefix, factory(fmt) -> quantizer), checked before the KVQuant default


def tag_file(tag):
    """codebook file of a tag: <outroot>/cb/cb_d8K256x2_post_cn_<tag>.pt, else cb_<tag>.pt (C1 k-means codebooks of
    other shapes, experiments/50_vq_cbspace/export_cb.py)"""
    path = os.path.join(SP.get("outroot"), "cb", f"cb_d8K256x2_post_cn_{tag}.pt")
    if not os.path.exists(path):
        path = os.path.join(SP.get("outroot"), "cb", f"cb_{tag}.pt")
    return path


def register_tag(tag):
    """'p'-format tag (V12_TAGS / V10_TAGS): format 'p<tag>' on cb_d8K256x2_post_cn_<tag>.pt"""
    p = os.path.join(SP.get("outroot"), "cb", f"cb_d8K256x2_post_cn_{tag}.pt")
    assert os.path.exists(p), p
    CB["p" + tag] = p
    POST.add("p" + tag)
    return "p" + tag


def register_block(tag, N, sides, sd=False):
    """block-mean format 'p<tag>b<N><sides lower>[s]' (E44_BMU '<tag>:<N>:<sides>[:s]')"""
    assert sides in ("K", "V", "KV"), sides
    path = tag_file(tag)
    assert os.path.exists(path), path
    fmt = f"p{tag}b{int(N)}{sides.lower()}{'s' if sd else ''}"
    CB[fmt] = path
    POST.add(fmt)
    BLOCK[fmt] = (int(N), sides, bool(sd))
    return fmt


def register_px(tag, N, sides, mode):
    """e11px format 'p<tag>b<N><sides lower><mode>' (E11_PX '<tag>:<N>:<sides>:<mode>')"""
    assert sides in ("K", "V", "KV") and mode in ("cb8", "cb8q8"), (sides, mode)
    path = tag_file(tag)
    assert os.path.exists(path), path
    fmt = f"p{tag}b{int(N)}{sides.lower()}{mode}"
    CB[fmt] = path
    POST.add(fmt)
    BLOCK[fmt] = (int(N), sides, False)
    PX[fmt] = mode
    return fmt


def register_clus(K):
    fmt = f"clus{int(K)}"
    POST.add(fmt)
    CLUS[fmt] = int(K)
    return fmt


def base_quant(fmt):
    for pre, fac in FACTORIES:
        if fmt.startswith(pre):
            return fac(fmt)
    if fmt.startswith("cv") or fmt.startswith("g"):
        raise KeyError(f"format {fmt}: its quantizer is registered by experiments/26_magicvq/mv_common.py (import it)")
    return KVQuant(CB[fmt])  # formats whose K codes are post-RoPE (the specrq/kvq kernel convention)


def make_quant(fmt):
    if fmt in CLUS:
        return ClusQuant(CLUS[fmt])
    q = base_quant(fmt)
    if fmt in PX:
        q = px_quantizer(q)
        print(f"[bmu] e11px {fmt}: e4m3 decode codebook, rel rms error per (layer, side) "
              f"min {min(min(e) for e in q.cb8_err):.4f} max {max(max(e) for e in q.cb8_err):.4f}", flush=True)
        return (PxBlockMuQuant if PX[fmt] == "cb8q8" else BlockMuQuant)(q, *BLOCK[fmt])
    return BlockMuQuant(q, *BLOCK[fmt]) if fmt in BLOCK else q


def known_format(fmt):
    return fmt in CB or fmt in BLOCK or fmt in CLUS or any(fmt.startswith(p) for p, _ in FACTORIES)


# ------------------------------------------------------------------------------------------------------------ names
def base_spec(n):
    """one draft name (no '@') -> dict(kind, ...) (the grammar of mv_common.draft_specs)"""
    if n == "exact":
        return {"kind": "exact"}
    elif n.startswith("snapkv"):
        return {"kind": "snapkv", "budget": int(n[6:]), "window": 32, "kernel": 5}
    elif n.startswith("topk"):
        return {"kind": "topk", "budget": int(n[4:])}
    elif n.startswith("evict"):
        return {"kind": "evict", "budget": int(n[5:]), "sinks": 16}
    elif n.startswith("kivi"):
        base, _, r = n.partition("+r")
        b, _, g = base[4:].partition("g")
        return {"kind": "kivi", "bits": int(b), "group": int(g) if g else 128, "R": int(r) if r else 0}
    elif n.startswith("hyb"):  # v4 hybrid: SnapKV-selected W tokens bf16 + every other token VQ (disjoint sets)
        m = re.fullmatch(r"hyb(\d+)([a-z0-9_]+?)L(\d)", n)
        assert m, n
        k = int(m.group(3))
        return {"kind": "hyb", "budget": int(m.group(1)), "fmt": m.group(2), "level": k, "lk": k, "lv": k, "R": 0}
    elif n.startswith("vq"):
        m = re.fullmatch(r"vq([a-z0-9_]+?)(?:L(\d)|K(\d)V(\d))(?:\+r(\d+))?", n)
        assert m, n
        fmt = m.group(1)
        lk, lv = (int(m.group(2)),) * 2 if m.group(2) else (int(m.group(3)), int(m.group(4)))
        return {"kind": "vq", "fmt": fmt, "level": max(lk, lv), "lk": lk, "lv": lv,
                "R": int(m.group(5)) if m.group(5) else 0}  # level 0 on a side = that side kept bf16
    else:
        raise ValueError(n)


def _backend_spec(name):
    """an e2e backend config name -> the spec of its tau view (the backend's reference_kv), or None"""
    try:
        from specrq import attn
        cls = attn.lookup(name)
    except (ValueError, ImportError):
        return None
    r = cls.reference_kv(name)
    if r is None:
        return None
    return base_spec(r) if isinstance(r, str) else dict(r)


def resolve(name):
    """draft name (no '@') -> spec: the tau grammar; names it does not know (or whose VQ format is not registered) go to
    the e2e backend of that name (specrq.attn registry) if one exists"""
    try:
        s = base_spec(name)
    except (ValueError, AssertionError):
        alt = _backend_spec(name)
        if alt is None:
            raise
        return alt
    if s.get("fmt") is not None and not known_format(s["fmt"]):
        alt = _backend_spec(name)
        if alt is not None:
            return alt
    return s


def draft_specs(names):
    """name -> dict(kind, ...) (+ 'wsrc' for an '@<src>' suffix). Bits/elem and bytes-equivalent window: bits_of()."""
    out = {}
    for n in names:
        b, at, src = n.partition("@")
        s = dict(resolve(b))
        if s.get("fmt") in BLOCK or s.get("fmt") in CLUS:  # hyb keeps in-round tokens bf16 too (never calls quant())
            assert (s["kind"] == "vq" and s["R"] > 0) or s["kind"] == "hyb", (b, "block-mean / cluster formats need an exact recent window +r<R> (or hyb)")
        if at:
            assert src in wsrc.SOURCES, (n, list(wsrc.SOURCES))
            s["wsrc"] = src
        out[n] = s
    return out


def drop_full(specs, ctx):
    """selection drafts whose budget covers the whole context are dropped (they equal exact)"""
    return {n: s for n, s in specs.items() if not (s["kind"] in ("evict", "snapkv", "topk") and s["budget"] >= ctx)}


def snap_budget(specs):
    """largest SnapKV budget (selection size made at the prefill), 0 = no selection"""
    return max([s["budget"] for s in specs.values() if s["kind"] in ("snapkv", "hyb")], default=0)


def make_kvqs(specs, make=None):
    """format -> quantizer for the VQ / hyb drafts, sinks kept exact (keep_first = SINKS; CommVQ 'cv..n': none)"""
    make = make or make_quant
    kvqs = {}
    for s in specs.values():
        if s["kind"] in ("vq", "hyb") and s["fmt"] not in kvqs:
            kvqs[s["fmt"]] = make(s["fmt"])
            kvqs[s["fmt"]].keep_first = 0 if (s["fmt"].startswith("cv") and s["fmt"].endswith("n")) else SINKS
    return kvqs


# ------------------------------------------------------------------------------------------------------------ bits
def kv_tokens_equiv(spec, kvqs, ctx):
    """Draft KV bytes read per step (per layer-head, in bf16-token units) at context ctx: eviction budget, or
    ctx * bits / 16 for the compressed part + bf16 sinks + bf16 recent window (codebooks / scales not counted)."""
    if spec["kind"] in ("evict", "snapkv", "topk"):  # snapkv: budget at decode start (+ generated tokens appended)
        return min(spec["budget"], ctx)
    if spec["kind"] == "exact":
        return ctx
    R = spec.get("R", 0)
    cbt = 0.0
    if spec["kind"] == "hyb":  # W bf16 (SnapKV set incl. its 32-token window) + the other ctx - W tokens VQ
        R = spec["budget"] - SINKS
    if spec["kind"] in ("vq", "hyb"):
        q = kvqs[spec["fmt"]]
        cbt = (q.cb_bytes() if hasattr(q, "cb_bytes") else
               (cb_bytes(q, spec["lk"]) + cb_bytes(q, spec["lv"])) / 2) / BF16_TOKEN_BYTES
    return (ctx - SINKS - R) * bits_of(spec, kvqs) / 16 + SINKS + R + cbt


def cb_bytes(q, level):
    """bytes of the codebooks (fp16 / bf16) read by a draft step using `level` stages (all layers, K and V); amortized
    over the batch in a real system (counted here per sequence = B = 1 view)."""
    return VF.cb_bytes(q.cb, level)


def bits_of(spec, kvqs):
    """bits / element averaged over K and V (a side at level 0 counts 16)."""
    if spec["kind"] in ("vq", "hyb"):
        q = kvqs[spec["fmt"]]
        if hasattr(q, "bits_k"):  # CommVQ: fixed rate per side
            bk, bv = q.bits_k(), q.bits_v()
        else:
            bk = VF.stage_bits(q.sizes, q.d, spec["lk"])
            bv = VF.stage_bits(q.sizes, q.d, spec["lv"]) + (16 / 128 if getattr(q, "vnorm", False) else 0)
        bk = bk if spec["lk"] else 16.0
        bv = bv if spec["lv"] else 16.0
        return (bk + bv) / 2
    if spec["kind"] == "kivi":
        return spec["bits"] + 32 / spec["group"]  # fp16 scale + zero per group
    return 16.0


# ------------------------------------------------------------------------------------------------------------ views
class LayerCtx:
    """one layer of the teacher-forced pass: f (model.M), l, P (prompt length), N (query positions P .. P+N-1),
    Tt = P + N, G, Kx / Vx [Tt, Hkv, D] fp32 target K (post-RoPE) / V, Kpre (pre-RoPE K), cos / sin [T, D], ipos (query
    positions), jall = arange(Tt), dev, snap (gen.new_snap dict: idx, win, p0)"""

    def __init__(self, **kw):
        self.__dict__.update(kw)

    def m_le(self, off, lo=0, hi=None):
        """mask of positions j in [lo, hi) with j <= i - off"""
        jj = self.jall[lo:self.Tt if hi is None else hi]
        ipos = self.ipos
        return lambda i0, i1: jj[None, :] <= (ipos[i0:i1, None] - off)

    def snap_lo(self):
        """start of the bf16 SnapKV window: P - win, or p0 - win in multi-turn (selection made at the turn-1 prefill)"""
        sn = self.snap
        return (self.P if sn.get("p0") is None else sn["p0"]) - sn["win"]


class View:
    kind = None

    def __init__(self, name, spec, q=None):
        self.name, self.spec, self.q = name, spec, q

    @property
    def group(self):
        return None

    def own_kv(self, lc, ks, ksr, vs):
        return ksr, vs

    def reference_kv(self, lc, ctx):
        raise NotImplementedError


class ExactView(View):
    kind = "exact"

    def reference_kv(self, lc, ctx):
        return lambda m: [(lc.Kx, lc.Vx, lc.m_le(m))]


class TopkView(View):
    kind = "topk"  # oracle: exact attention restricted to the top-k scores per query head

    def reference_kv(self, lc, ctx):
        return lambda m: [(lc.Kx, lc.Vx, lc.m_le(m), self.spec["budget"])]


class SnapView(View):
    kind = "snapkv"

    def reference_kv(self, lc, ctx):
        sel = lc.snap["idx"][lc.l][:, : self.spec["budget"] - lc.snap["win"]]  # [Hkv, n] per kv-head token indices
        ns = sel.shape[1]
        ix = sel[..., None].expand(-1, -1, lc.f.D)
        Ks = torch.gather(lc.Kx.transpose(0, 1), 1, ix).transpose(0, 1)
        Vs = torch.gather(lc.Vx.transpose(0, 1), 1, ix).transpose(0, 1)
        lo, Tt, dev = lc.snap_lo(), lc.Tt, lc.dev
        return lambda m: [(Ks, Vs, lambda i0, i1: torch.ones(i1 - i0, ns, dtype=torch.bool, device=dev)),
                          (lc.Kx[lo:Tt], lc.Vx[lo:Tt], lc.m_le(m, lo, Tt))]


class EvictView(View):
    kind = "evict"

    def reference_kv(self, lc, ctx):
        W, S0 = self.spec["budget"] - self.spec["sinks"], self.spec["sinks"]
        lo, Tt, ipos = max(S0, lc.P - W - lc.G), lc.Tt, lc.ipos
        jw = lc.jall[lo:Tt]
        return lambda m: [(lc.Kx[:S0], lc.Vx[:S0], lc.m_le(m, 0, S0)),
                          (lc.Kx[lo:Tt], lc.Vx[lo:Tt], lambda i0, i1: (jw[None, :] <= ipos[i0:i1, None] - m)
                           & (jw[None, :] > ipos[i0:i1, None] - W))]


def _recent(lc, Kc, Vc, R):
    """parts of a compressed context Kc / Vc [Tt, ...] with the R most recent positions before each query bf16"""
    if R == 0:
        return lambda m: [(Kc, Vc, lc.m_le(m))]
    lo, Tt, ipos, jall = max(0, lc.P - R - lc.G), lc.Tt, lc.ipos, lc.jall
    jw = jall[lo:Tt]
    return lambda m: [(Kc, Vc, lambda i0, i1: (jall[None, :] <= ipos[i0:i1, None] - m)
                       & (jall[None, :] <= ipos[i0:i1, None] - R)),
                      (lc.Kx[lo:Tt], lc.Vx[lo:Tt], lambda i0, i1: (jw[None, :] <= ipos[i0:i1, None] - m)
                       & (jw[None, :] > ipos[i0:i1, None] - R))]


class VQView(View):
    kind = "vq"

    @property
    def group(self):
        return ("vq", self.spec["fmt"])

    def own_kv(self, lc, ks, ksr, vs):
        s = self.spec
        if s["R"] != 0:  # in-round tokens bf16
            return ksr, vs
        q_, l, G, P, N = self.q, lc.l, lc.G, lc.P, lc.N  # own in-round KV stored VQ-encoded
        lk, lv = s["lk"], s["lv"]
        if lk and s["fmt"] in POST:
            ksr = q_.quant(l, 0, ksr, [lk])[lk]
        elif lk:
            ksr = rope(q_.quant(l, 0, ks, [lk])[lk], lc.cos[None, P:P + N].expand(G, -1, -1),
                       lc.sin[None, P:P + N].expand(G, -1, -1))
        if lv:
            vs = q_.quant(l, 1, vs, [lv])[lv]
        return ksr, vs

    def reference_kv(self, lc, ctx):
        s = self.spec
        return _recent(lc, ctx[(s["fmt"], "K", s["lk"])], ctx[(s["fmt"], "V", s["lv"])], s.get("R", 0))


class KiviView(View):
    kind = "kivi"

    def __init__(self, name, spec, q=None):
        super().__init__(name, spec, q)
        self.post = spec.get("post", OPTS["kivi_post"])  # spec "post" (e2e kvq backends: True) wins over the run option

    @property
    def group(self):
        return ("kivi", self.spec["bits"], self.spec["group"], self.post)

    def reference_kv(self, lc, ctx):
        s = self.spec
        Kc, Vc = ctx[("kivi", s["bits"], s["group"], self.post)]
        return _recent(lc, Kc, Vc, s.get("R", 0))


class HybView(View):
    """VQ context with the SnapKV-selected tokens (per kv-head) and the SnapKV window (last `win` prompt tokens +
    generated tokens) replaced by the exact bf16 KV: one softmax over the disjoint union == LSE merge of the bf16 part
    and the VQ part"""
    kind = "hyb"

    @property
    def group(self):
        return ("vq", self.spec["fmt"])

    def reference_kv(self, lc, ctx):
        s = self.spec
        hk = ctx[(s["fmt"], "K", s["lk"])].clone()
        hv = ctx[(s["fmt"], "V", s["lv"])].clone()
        sel = lc.snap["idx"][lc.l][:, : s["budget"] - lc.snap["win"]]
        ix = sel[..., None].expand(-1, -1, lc.f.D)
        hk.transpose(0, 1).scatter_(1, ix, lc.Kx.transpose(0, 1).gather(1, ix))
        hv.transpose(0, 1).scatter_(1, ix, lc.Vx.transpose(0, 1).gather(1, ix))
        lo, Tt = lc.snap_lo(), lc.Tt
        hk[lo:Tt], hv[lo:Tt] = lc.Kx[lo:Tt], lc.Vx[lo:Tt]
        return lambda m: [(hk, hv, lc.m_le(m))]


E4MAX = 448.0


def fp8_scales(lc, mode):
    """dequant scales [Hkv, D] of K (post-RoPE) / V of this layer (cached on lc): absmax over the prompt positions [0, P)
    of the bf16-rounded KV / 448 (e2e fp8kv.build), or 1.0"""
    key = "_fp8_sc_" + mode
    if not hasattr(lc, key):
        if mode == "one":
            one = torch.ones(lc.Kx.shape[1:], device=lc.Kx.device)
            sc = (one, one)
        else:
            sc = tuple((x[:lc.P].bfloat16().float().abs().amax(0) / E4MAX).clamp(min=2.0 ** -30) for x in (lc.Kx, lc.Vx))
        setattr(lc, key, sc)
    return getattr(lc, key)


def fp8_fake(x, sc):
    """e4m3 fake quantisation of the bf16-rounded x with dequant scale sc (broadcast over the last two dims)"""
    return (x.bfloat16().float() / sc).clamp(-E4MAX, E4MAX).to(torch.float8_e4m3fn).float() * sc


class Fp8View(View):
    """e2e fp8kv[s1][+r<R>]: the e4m3 copy of the target KV (scales from the prompt KV), own in-round K / V e4m3 when R = 0
    (the e2e draft writes them into its e4m3 copy), bf16 otherwise (window)"""
    kind = "fp8kv"

    @property
    def group(self):
        return ("fp8kv", self.spec["scale"], bool(self.spec.get("R", 0)))

    def own_kv(self, lc, ks, ksr, vs):
        if self.spec.get("R", 0):
            return ksr, vs
        sk, sv = fp8_scales(lc, self.spec["scale"])
        return fp8_fake(ksr, sk), fp8_fake(vs, sv)

    def reference_kv(self, lc, ctx):
        s = self.spec
        Kc, Vc = ctx[("fp8kv", s["scale"], bool(s.get("R", 0)))]
        return _recent(lc, Kc, Vc, s.get("R", 0))


VIEWS = {c.kind: c for c in (ExactView, TopkView, SnapView, EvictView, VQView, KiviView, HybView, Fp8View)}


def register_view(kind, cls):
    VIEWS[kind] = cls
    return cls


def views_for(specs, kvqs):
    """name -> View of each draft (kvqs: format -> quantizer, make_kvqs)"""
    return {n: VIEWS[s["kind"]](n, s, kvqs.get(s.get("fmt"))) for n, s in specs.items()}


def attend_for(views):
    """attend_px if a draft reads an e11px cb8q8 format (its K context is registered), else attend"""
    return attend_px if any(isinstance(v.q, PxBlockMuQuant) for v in views.values()) else attend


# ------------------------------------------------------------------------------------------------------------ contexts
def vq_context(key, lc, views):
    """the format's fake-quant K (post-RoPE) / V of positions [0, Tt) at every level the group's drafts read"""
    fmt = key[1]
    q_ = views[0].q
    lks = sorted({v.spec["lk"] for v in views} - {0})
    lvs = sorted({v.spec["lv"] for v in views} - {0})
    post = fmt in POST
    l, Kx, Vx, Kpre, Tt = lc.l, lc.Kx, lc.Vx, lc.Kpre, lc.Tt
    ctxs = {(fmt, "K", 0): Kx, (fmt, "V", 0): Vx}
    if lks:
        rk = q_.quant_pos(l, 0, (Kx if post else Kpre)[None], lks, 0)
        for lk in lks:
            ctxs[(fmt, "K", lk)] = rk[lk][0] if post else rp(rk[lk][0], lc.cos[:Tt], lc.sin[:Tt])
        del rk
    if lvs:
        rv = q_.quant_pos(l, 1, Vx[None], lvs, 0)
        for lv in lvs:
            ctxs[(fmt, "V", lv)] = rv[lv][0]
        del rv
    return ctxs


def kivi_context(key, lc, views):
    b, gsz = key[1], key[2]
    Kpre, Vx, Tt = lc.Kpre, lc.Vx, lc.Tt
    c, s = lc.cos[:Tt], lc.sin[:Tt]
    if views[0].post:  # E44_KIVI_POST: quantize the post-RoPE K (rotate, quantize, rotate back; tf_pass rotates again)
        kq = rp(kivi_fake(rp(Kpre, c, s), b, 0, gsz), c, -s)
    else:
        kq = kivi_fake(Kpre, b, 0, gsz)
    kq[:SINKS] = Kpre[:SINKS]
    vq = kivi_fake(Vx, b, 1, gsz); vq[:SINKS] = Vx[:SINKS]
    return {key: (rp(kq, c, s), vq)}


def fp8_context(key, lc, views):
    """e4m3 fake-quantised K (post-RoPE) / V of positions [0, Tt); with a bf16 window (key[2]) the 16 sinks stay exact"""
    sk, sv = fp8_scales(lc, key[1])
    kq, vq = fp8_fake(lc.Kx, sk), fp8_fake(lc.Vx, sv)
    if key[2]:
        kq[:SINKS], vq[:SINKS] = lc.Kx[:SINKS], lc.Vx[:SINKS]
    return {key: (kq, vq)}


CONTEXTS = {"vq": vq_context, "kivi": kivi_context, "fp8kv": fp8_context}


def group_context(key, lc, views):
    return {} if key is None else CONTEXTS[key[0]](key, lc, views)
