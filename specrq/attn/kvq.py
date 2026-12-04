"""Scalar low-bit KV draft (KIVI / QServe / QuantSpec family; E13 baselines, 2026-12-04): kvq<b>[g<G>][+r<R>], b in {2, 4}.

Quantisation = the tau view kivi<b>g<G>+r<R> with post-RoPE K (specrq/tau/quant.py kivi_fake; views.KiviView with
spec "post": True, = the E44_KIVI_POST variant, as KIVI and our cache store K): asymmetric, L = 2^b - 1 levels,
  K: per channel over groups of G consecutive token positions (group gi = positions [gi G, (gi + 1) G), absolute),
  V: per token over groups of G channels (G divides 128),
  s = max((hi - lo) / L, 1e-6), code = rint((x - lo) / s) clamped to [0, L] (fp32, as kivi_fake), stored scale / zero
  (lo) fp16; dequant = code * s16 + lo16.
Default G = 32 (KIVI's default; the tau grammar's default is 128: kvq<b> without g means g128 like kivi<b>).
Layout (all layers): codes packed planar, W = 128 b / 8 bytes per token row, byte j holds channels j + p W (p < 8 / b) at
bits p b (so the kernel unpacks a plane with one shift + mask in the loaded layout):
  kc, vc   uint8 [NL, B, Hkv, T, W]
  ks, kz   fp16  [NL, B, Hkv, ceil(T / G), 128]       (K scale / zero per (group, channel))
  vs, vz   fp16  [NL, B, Hkv, T, 128 / G]             (V scale / zero per (token, channel group))
Coded region [16, qend), qend = min(qpos + 1 - R, cend[b]) (>= 16), cend = end of the complete, verified groups; bf16 from the
target cache: sinks [0, 16) and the window [qend, qpos] (incomplete groups stay bf16, like the VQ draft's block encode). The
16 sinks are inside group 0's statistics (as kivi_fake) but read bf16.
  build ("compress")   codes of every complete group of the prompt [0, floor(P / G) G); cend = floor(P / G) G
  on_round ("encode")  codes of the groups completed by this round's accepted tokens ([cend, floor(length / G) G), at most
                       ceil((gamma + 1) / G) + 1 groups per sequence), then cend = floor(length / G) G
  on_reset             cend back to the prompt value (the codes beyond are rewritten before they are read)
  draft step           writes its own K / V bf16 into the target cache (window), attention = _kq_partial over the coded
                       region (in-kernel unpack + dequant, fp16 dots, fp32 accumulation) + kern.bf_partial over sinks +
                       window, one log-sum-exp combine; split counts tuned over the bf16 candidates (+ --bf16_wave_chunks)
vs tau: tau codes every position <= i - R (the last group padded); e2e codes a group only once it is complete and
verified (as attn/vqb.py); with R >= G the coded sets agree except for groups completed within the last R positions.
tau numerics: fp32 scale / zero and the fp32 rotated K; e2e: fp16 scale / zero of the bf16 cache values.
"""
from __future__ import annotations

import re

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

from . import kern as EK
from . import tune as T
from .base import D, NL, SINKS, AttentionBackend, Step, tbytes

NAME_RE = re.compile(r"kvq(2|4)(?:g(\d+))?(?:\+r(\d+))?")


@triton.jit
def _kq_enc(TC, KC, VC, KS, KZ, VS, VZ, CEND, LEN, s_tlk, s_tb, s_th, s_tt, cb_bh, ks_bh, vs_bh, n_bh,
            BITS: tl.constexpr, GS: tl.constexpr, B: tl.constexpr, HKV: tl.constexpr, D: tl.constexpr,
            NGMAX: tl.constexpr, FROM_LEN: tl.constexpr):
    """codes of the groups [CEND[b] / GS + pid1] below the target (LEN[b] floor GS; FROM_LEN False: LEN[b] is the group end
    directly). Program (l * B * Hkv + b * Hkv + h, j): one group of K and V of one (layer, seq, kv-head)."""
    pid = tl.program_id(0)
    j = tl.program_id(1)
    h = pid % HKV
    b = (pid // HKV) % B
    l = pid // (HKV * B)
    gi = tl.load(CEND + b) // GS + j
    gend = tl.load(LEN + b) // GS
    if gi < gend:
        L: tl.constexpr = (1 << BITS) - 1
        PER: tl.constexpr = 8 // BITS
        DB: tl.constexpr = D * BITS // 8
        NG: tl.constexpr = D // GS
        tt = gi * GS + tl.arange(0, GS)
        dd = tl.arange(0, D)
        base = l.to(tl.int64) * s_tlk + b.to(tl.int64) * s_tb + h * s_th  # K at kv 0; V at + s_tlk // 2 (kv stride)
        k = tl.load(TC + base + tt[:, None].to(tl.int64) * s_tt + dd[None, :]).to(tl.float32)
        v = tl.load(TC + base + s_tlk // 2 + tt[:, None].to(tl.int64) * s_tt + dd[None, :]).to(tl.float32)
        bh = (l * B + b) * HKV + h
        # K: per channel over the GS tokens
        lo = tl.min(k, 0)
        rk = tl.max(k, 0) - lo
        s = tl.maximum(rk * (1.0 / L), 1e-6)  # = kivi_fake in torch: a CUDA tensor / python scalar multiplies by 1 / L
        qk = tl.minimum(tl.maximum(libdevice.rint(tl.math.div_rn(k - lo[None, :], s[None, :])), 0.0), L).to(tl.int32)
        tl.store(KS + bh.to(tl.int64) * ks_bh + gi * D + dd, s.to(tl.float16))
        tl.store(KZ + bh.to(tl.int64) * ks_bh + gi * D + dd, lo.to(tl.float16))
        # V: per token over channel groups of GS
        v3 = tl.reshape(v, [GS, NG, GS])
        vlo = tl.min(v3, 2)
        rv = tl.max(v3, 2) - vlo
        vsc = tl.maximum(rv * (1.0 / L), 1e-6)
        qv = tl.minimum(tl.maximum(libdevice.rint(tl.math.div_rn(v3 - vlo[:, :, None], vsc[:, :, None])), 0.0), L)
        qv = tl.reshape(qv, [GS, D]).to(tl.int32)
        ng = tl.arange(0, NG)
        vo = bh.to(tl.int64) * vs_bh + tt[:, None] * NG + ng[None, :]
        tl.store(VS + vo, vsc.to(tl.float16))
        tl.store(VZ + vo, vlo.to(tl.float16))
        # planar packing: byte j of a row holds channels j + p DB (p = 0 .. PER - 1) at bits p BITS
        sh = (dd // DB) * BITS
        pk = tl.sum(tl.reshape(qk << sh[None, :], [GS, PER, DB]), 1)
        pv = tl.sum(tl.reshape(qv << sh[None, :], [GS, PER, DB]), 1)
        db = tl.arange(0, DB)
        co = bh.to(tl.int64) * cb_bh + tt[:, None].to(tl.int64) * DB + db[None, :]
        tl.store(KC + co, pk.to(tl.uint8))
        tl.store(VC + co, pv.to(tl.uint8))


@triton.jit
def _qplane(qrow, rvalid, f, ang_pos, qk_scale, P0: tl.constexpr, W: tl.constexpr, D: tl.constexpr):
    """channels [P0, P0 + W) of the RoPE'd, scaled q rows (= _bf_partial's q arithmetic) -> fp16 [BM, W]"""
    dd = P0 + tl.arange(0, W)
    q = tl.load(qrow + dd[None, :], mask=rvalid[:, None], other=0.0).to(tl.float32)
    qp = tl.load(qrow + ((dd + D // 2) % D)[None, :], mask=rvalid[:, None], other=0.0).to(tl.float32)
    ang = ang_pos[:, None] * tl.load(f + (dd % (D // 2)))[None, :]
    sgn = tl.where(dd < D // 2, -1.0, 1.0)
    return ((q * tl.cos(ang) + sgn[None, :] * qp * tl.sin(ang)) * qk_scale).to(tl.float16)


@triton.jit
def _kplane(kb, ksb, kzb, go, m2, P: tl.constexpr, BITS: tl.constexpr, W: tl.constexpr):
    """K plane P (channels [P W, (P + 1) W)) of a tile: code (bits [P BITS, (P + 1) BITS) of each byte) * s + zero, fp16"""
    LM: tl.constexpr = (1 << BITS) - 1
    c = ((kb >> (P * BITS)) & LM).to(tl.float16)
    o = go + P * W
    return c * tl.load(ksb + o, mask=m2, other=0.0) + tl.load(kzb + o, mask=m2, other=0.0)


@triton.jit
def _vplane(vb, vsb, vzb, vrow, m1, P: tl.constexpr, BITS: tl.constexpr, W: tl.constexpr, GS: tl.constexpr):
    """V plane P of a tile: code * s + zero with the per-token scale / zero of the channel group(s) of the plane, fp16"""
    LM: tl.constexpr = (1 << BITS) - 1
    c = ((vb >> (P * BITS)) & LM).to(tl.float16)
    g0: tl.constexpr = P * W // GS
    s0 = tl.load(vsb + vrow + g0, mask=m1, other=0.0)
    z0 = tl.load(vzb + vrow + g0, mask=m1, other=0.0)
    if W > GS:  # two channel groups in the plane (W = 2 GS)
        s1 = tl.load(vsb + vrow + g0 + 1, mask=m1, other=0.0)
        z1 = tl.load(vzb + vrow + g0 + 1, mask=m1, other=0.0)
        first = (tl.arange(0, W) < GS)[None, :]
        return c * tl.where(first, s0[:, None], s1[:, None]) + tl.where(first, z0[:, None], z1[:, None])
    return c * s0[:, None] + z0[:, None]


@triton.jit
def _kq_partial(QKV, KC, VC, KS, KZ, VS, VZ, INVF, OP, MP, LP, LO, HI, QPOS, chunk, qk_scale, sq_r, cb_bh, ks_bh, vs_bh,
                SPT, OFF, BITS: tl.constexpr, GS: tl.constexpr, HKV: tl.constexpr, G: tl.constexpr, M: tl.constexpr,
                BM: tl.constexpr, D: tl.constexpr, BN: tl.constexpr):
    """= kern._bf_partial (no index list) over the coded rows [LO[b], HI[b]) of one layer's packed K / V codes (kc / vc
    [B, Hkv, T, W], W = D BITS / 8 bytes per row, PLANAR: byte j holds channels j + p W, p = 0 .. 8 / BITS - 1, at bits
    p BITS). The rows are loaded once as [BN, W] bytes (vector loads); plane p is a shift + mask in the loaded layout (no
    join / reshape), so the score is a sum of 8 / BITS dots over W-channel planes and the output has one accumulator per
    plane. Dequant code * s + zero per element in fp16 (K: the scale / zero row of each token's group; V: the token's
    scale / zero of the plane's channel group(s), broadcast), fp16 dots, fp32 accumulation."""
    bh = tl.program_id(0)
    sp = tl.program_id(1)
    b = bh // HKV
    lo = tl.load(LO + b)
    hi = tl.load(HI + b)
    qpos = tl.load(QPOS + b)
    nv = hi - lo
    h = bh % HKV
    NP: tl.constexpr = 8 // BITS
    W: tl.constexpr = D // NP
    NG: tl.constexpr = D // GS
    rows = tl.arange(0, BM)
    rm = rows // G
    rg = rows % G
    rvalid = rows < G * M
    qrow = QKV + (b * M + rm)[:, None] * sq_r + (h * G + rg)[:, None] * D
    apos = (qpos + rm).to(tl.float32)
    q0 = _qplane(qrow, rvalid, INVF, apos, qk_scale, 0, W, D)
    q1 = _qplane(qrow, rvalid, INVF, apos, qk_scale, W, W, D)
    if NP == 4:
        q2 = _qplane(qrow, rvalid, INVF, apos, qk_scale, 2 * W, W, D)
        q3 = _qplane(qrow, rvalid, INVF, apos, qk_scale, 3 * W, W, D)
    lim = qpos + rm
    start = sp * chunk
    end = tl.minimum(start + chunk, nv)
    m_i = tl.full([BM], float("-inf"), dtype=tl.float32)
    l_i = tl.zeros([BM], dtype=tl.float32)
    a0 = tl.zeros([BM, W], dtype=tl.float32)
    a1 = tl.zeros([BM, W], dtype=tl.float32)
    a2 = tl.zeros([BM, W], dtype=tl.float32)
    a3 = tl.zeros([BM, W], dtype=tl.float32)
    kcb = KC + bh.to(tl.int64) * cb_bh
    vcb = VC + bh.to(tl.int64) * cb_bh
    ksb = KS + bh.to(tl.int64) * ks_bh
    kzb = KZ + bh.to(tl.int64) * ks_bh
    vsb = VS + bh.to(tl.int64) * vs_bh
    vzb = VZ + bh.to(tl.int64) * vs_bh
    ww = tl.arange(0, W)
    for t0 in range(start, end, BN):
        v = t0 + tl.arange(0, BN)
        vm = v < end
        pos = lo + v
        m2 = vm[:, None]
        kb = tl.load(kcb + pos[:, None] * W + ww[None, :], mask=m2, other=0)
        go = (pos // GS)[:, None] * D + ww[None, :]
        s = tl.dot(q0, tl.trans(_kplane(kb, ksb, kzb, go, m2, 0, BITS, W)))
        s += tl.dot(q1, tl.trans(_kplane(kb, ksb, kzb, go, m2, 1, BITS, W)))
        if NP == 4:
            s += tl.dot(q2, tl.trans(_kplane(kb, ksb, kzb, go, m2, 2, BITS, W)))
            s += tl.dot(q3, tl.trans(_kplane(kb, ksb, kzb, go, m2, 3, BITS, W)))
        s = tl.where((pos[None, :] <= lim[:, None]) & vm[None, :], s, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(s, 1))
        m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
        alpha = tl.exp2(m_i - m_safe)
        p = tl.exp2(s - m_safe[:, None])
        l_i = l_i * alpha + tl.sum(p, 1)
        p16 = p.to(tl.float16)
        vb = tl.load(vcb + pos[:, None] * W + ww[None, :], mask=m2, other=0)
        vrow = pos * NG
        a0 = a0 * alpha[:, None] + tl.dot(p16, _vplane(vb, vsb, vzb, vrow, vm, 0, BITS, W, GS))
        a1 = a1 * alpha[:, None] + tl.dot(p16, _vplane(vb, vsb, vzb, vrow, vm, 1, BITS, W, GS))
        if NP == 4:
            a2 = a2 * alpha[:, None] + tl.dot(p16, _vplane(vb, vsb, vzb, vrow, vm, 2, BITS, W, GS))
            a3 = a3 * alpha[:, None] + tl.dot(p16, _vplane(vb, vsb, vzb, vrow, vm, 3, BITS, W, GS))
        m_i = m_new
    o = (bh * SPT + OFF + sp) * BM + rows
    tl.store(OP + o[:, None] * D + ww[None, :], a0)
    tl.store(OP + o[:, None] * D + W + ww[None, :], a1)
    if NP == 4:
        tl.store(OP + o[:, None] * D + 2 * W + ww[None, :], a2)
        tl.store(OP + o[:, None] * D + 3 * W + ww[None, :], a3)
    tl.store(MP + o, m_i)
    tl.store(LP + o, l_i)


KCFG = {"BN": 64, "warps": 4, "stages": 1}  # tile / launch of _kq_partial (kbench.py --kcfg); best of the A100 and 4090 sweeps
# (32k B1, BN:warps:stages 64:4:1 / 32:4:1 / 64:8:1 / 128:8:1 / 64:4:2 / 64:4:3; software pipelining is 1.6-1.8x slower)


def kq_partial(qkv, d, l, inv, ws, spt, off, splits, chunk, lo, hi, qpos, M, G):
    OP, MP, LP, BM = ws
    B, hkv = d.st.B, d.m.hkv
    kc, vc = d.kc[l], d.vc[l]
    _kq_partial[(B * hkv, splits)](qkv, kc, vc, d.ks[l], d.kz[l], d.vs[l], d.vz[l], inv, OP, MP, LP, lo, hi, qpos, chunk,
                                   D ** -0.5 * EK.LOG2E, qkv.stride(0), kc.stride(1), d.ks.stride(2), d.vs.stride(2),
                                   spt, off, BITS=d.bits, GS=d.G, HKV=hkv, G=G, M=M, BM=BM, D=D, BN=KCFG["BN"],
                                   num_warps=KCFG["warps"], num_stages=KCFG["stages"])


def kq_encode(d, tc, cend, target, ngmax, from_len=True):
    B, hkv = d.st.B, d.m.hkv
    _kq_enc[(NL * B * hkv, ngmax)](tc, d.kc, d.vc, d.ks, d.kz, d.vs, d.vz, cend, target, tc.stride(0), tc.stride(2),
                                   tc.stride(3), tc.stride(4), d.kc.stride(2), d.ks.stride(2), d.vs.stride(2), B * hkv,
                                   BITS=d.bits, GS=d.G, B=B, HKV=hkv, D=D, NGMAX=ngmax, FROM_LEN=from_len,
                                   num_warps=4)


class KVQStep(Step):
    def __init__(self, be, M, m0, plan):
        m, st = be.m, be.st
        self.m, self.st, self.M, self.m0, self.d = m, st, M, m0, be
        B, hkv = st.B, m.hkv
        dev = "cuda"
        self.qpos = torch.zeros(B, dtype=torch.int32, device=dev)
        self.qend = torch.zeros(B, dtype=torch.int32, device=dev)  # end of the coded range = start of the bf16 window
        self.bhi = torch.zeros(B, dtype=torch.int32, device=dev)
        self.blo = self.qend
        self.vhi = torch.zeros(B * hkv, dtype=torch.int32, device=dev)
        self.out = torch.empty(B * M, m.hq * D, dtype=torch.bfloat16, device=dev)
        self.plan = plan  # ((coded splits, chunk), (bf16 sinks + window splits, chunk))
        (sq, _), wb = plan
        self.spt = max(1, sq + (wb[0] if wb else 0))
        self.ws = EK.workspace(B, hkv, m.G, M, self.spt)

    def _prep(self):
        d = self.d
        torch.add(self.qpos, 1 - d.R, out=self.qend)
        torch.minimum(self.qend, d.cend, out=self.qend)
        self.qend.clamp_(min=SINKS)
        torch.add(self.qpos, self.M, out=self.bhi)

    def attend(self, qkv, l):
        m, st, d, M = self.m, self.st, self.d, self.M
        (sq, cq), (bs, bch) = self.plan
        tcl = st.tc[l]
        EK.append_kv(qkv, tcl, m.inv, self.qpos, M, m.hq)
        kq_partial(qkv, d, l, m.inv, self.ws, self.spt, 0, sq, cq, d.lo16, self.qend, self.qpos, M, m.G)
        EK.bf_partial(qkv, tcl[0], tcl[1], m.inv, self.ws, self.spt, sq, bs, bch, self.blo, self.bhi, self.qpos, M, m.G,
                      d.sidx, d.snid)
        return EK.combine(self.ws, self.spt, self.out, st.B, m.hkv, m.G, M)


class KVQ(AttentionBackend):
    """kvq<b>[g<G>][+r<R>] (module doc)"""
    kind = "kvq"

    def __init__(self, name, m, st, cb=None):
        super().__init__(name, m, st, cb)
        g = NAME_RE.fullmatch(name)
        self.bits = int(g.group(1))
        self.G = int(g.group(2)) if g.group(2) else 128
        self.R = int(g.group(3)) if g.group(3) else 0
        assert D % self.G == 0 and (self.G & (self.G - 1)) == 0 and 2 * self.G >= D * self.bits // 8, name  # <= 2 V groups per plane

    @classmethod
    def matches(cls, name):
        return NAME_RE.fullmatch(name) is not None

    def _alloc(self):
        st, hkv, dev = self.st, self.m.hkv, "cuda"
        B, Tt, G = st.B, st.T, self.G
        Tg = -(-Tt // G) * G
        db = D * self.bits // 8
        self.kc = torch.zeros(NL, B, hkv, Tg, db, dtype=torch.uint8, device=dev)
        self.vc = torch.zeros_like(self.kc)
        self.ks = torch.zeros(NL, B, hkv, Tg // G, D, dtype=torch.float16, device=dev)
        self.kz = torch.zeros_like(self.ks)
        self.vs = torch.zeros(NL, B, hkv, Tg, D // G, dtype=torch.float16, device=dev)
        self.vz = torch.zeros_like(self.vs)
        self.cend = torch.zeros(B, dtype=torch.int32, device=dev)
        self.cend0 = torch.tensor([P // G * G for P in st.P_list], dtype=torch.int32, device=dev)
        self.p_t = torch.tensor(st.P_list, dtype=torch.int32, device=dev)
        self.lo16 = torch.full((B,), SINKS, dtype=torch.int32, device=dev)
        self.sidx = torch.arange(SINKS, dtype=torch.int32, device=dev).repeat(B, hkv, 1).contiguous()
        self.snid = torch.full((B * hkv,), SINKS, dtype=torch.int32, device=dev)

    @torch.no_grad()
    def build(self, tc, qlast):
        if not hasattr(self, "kc"):
            self._alloc()
        self.cend.zero_()
        kq_encode(self, tc, self.cend, self.p_t, -(-self.st.Pmax // self.G))
        self.cend.copy_(self.cend0)

    def on_reset(self):
        if hasattr(self, "cend"):
            self.cend.copy_(self.cend0)

    def on_round(self, st, gamma):
        """codes of the groups completed by the accepted tokens of this round, then cend = floor(length / G) G"""
        ng = -(-(gamma + 1) // self.G) + 1

        def enc_fn():
            kq_encode(self, st.tc, self.cend, st.length, ng)
            torch.floor_divide(st.length, self.G, out=self.cend)
            self.cend.mul_(self.G)
        return enc_fn

    def free(self):
        for k in ("kc", "vc", "ks", "kz", "vs", "vz", "cend", "cend0", "p_t", "lo16", "sidx", "snid"):
            if hasattr(self, k):
                delattr(self, k)

    def step(self, M, m0=0, plan=None):
        return KVQStep(self, M, m0, plan)

    def nv_max(self, st):
        return self.R + self.G + SINKS + 2 * (st.cap - st.gen), st.T

    def tune(self, M, timeit):
        st = self.st
        B, hkv = st.B, self.m.hkv
        nb, nq = self.nv_max(st)
        cq = T.bf_candidates(B, hkv, nq)
        if T.BF_WAVE:
            cq = sorted(set(cq) | set(T.bf_wave_candidates(B, hkv, nq)["cands"]))
        cw = sorted({T.split_plan(B, hkv, nb, 64, tp) for tp in (64, 128, 256)})
        res = {}
        best = T.search(cq, cw, cw[0], timeit, res, True)
        return best[1], {"attn_ms": best[0], "candidates": res, "kvq_cands": cq}

    def memory_bytes(self):
        return {"kvq_codes": tbytes(getattr(self, "kc", None), getattr(self, "vc", None)),
                "kvq_scales": tbytes(getattr(self, "ks", None), getattr(self, "kz", None), getattr(self, "vs", None),
                                     getattr(self, "vz", None))}

    def bits_per_elem(self):
        """stored bits per K / V element incl. the fp16 scale + zero per group of G"""
        return self.bits + 32 / self.G

    def describe(self):
        return {"name": self.name, "kind": self.kind, "bits": self.bits, "group": self.G, "R": self.R,
                "bits_per_elem": self.bits_per_elem(),
                "window": f"codes [16, min(qpos + 1 - {self.R}, end of complete verified groups)) + bf16 sinks [0, 16) and "
                          "window from the target cache",
                "quant": "KIVI (kivi_fake): post-RoPE K per channel over G tokens, V per token over G channels, "
                         "asymmetric, fp16 scale / zero"}

    @classmethod
    def reference_kv(cls, name):
        g = NAME_RE.fullmatch(name)
        return {"kind": "kivi", "bits": int(g.group(1)), "group": int(g.group(2)) if g.group(2) else 128,
                "R": int(g.group(3)) if g.group(3) else 0, "post": True}
