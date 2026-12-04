"""fp8 (e4m3) KV draft (E13 baselines, 2026-12-04): the draft reads an fp8 e4m3 copy of the target's bf16 KV cache.

Config names  fp8kv[s1][+r<R>]
  fp8kv       calibrated scales: per (layer, K / V, seq, kv-head, channel) s = absmax over the prompt's cached positions
              [0, P) / 448 (the prefill KV of that sequence; generated tokens use the same scales, values beyond 448 s
              saturate); stored byte = e4m3(x / s) (round to nearest even, = torch .to(float8_e4m3fn) after the clamp)
  fp8kvs1     scale 1.0 everywhere (vLLM's default when no scales are calibrated; values below 2^-6 become e4m3 subnormals)
  +r<R>       optional: 16 sinks and the R most recent positions read bf16 from the target cache (the VQ draft's layout,
              vqp..+r128); without it every position (sinks and the draft's own in-round tokens included) is read fp8
Layout: buf uint8 [NL, 2, B, Hkv, T, D] (e4m3 bytes, the target cache's T and strides), scales sc fp32 [NL, 2, B, Hkv, D].
  build ("compress")   scales from the prefill KV, then e4m3 of positions [0, P_b) of every sequence
  on_round ("encode")  e4m3 of the gamma + 1 verified positions [old_len, old_len + gamma] from the target cache (rejected
                       positions are rewritten before they are read, as snapkvc)
  draft step, R = 0    writes its own K / V (RoPE at qpos) as e4m3 into buf at qpos and reads buf rows [0, qpos]
  draft step, R > 0    writes its own K / V bf16 into the target cache (as the VQ / SnapKV drafts) and reads buf rows
                       [16, qpos + 1 - R) + bf16 sinks [0, 16) and window [qpos + 1 - R, qpos] from the target cache
                       (two partial kernels, one log-sum-exp combine; the window partial is kern.bf_partial with the sinks
                       as its index list, = the VQ draft's bf16 part)
Attention ("ours", every mode): _f8_partial, a copy of kern._bf_partial that loads e4m3 bytes and converts them in
  software (the A100 has no fp8 tensor-core / cvt instructions; Triton 3.0 has no fp8e4nv on sm_80): fp16 bits
  ((b & 0x80) << 8) | ((b & 0x7f) << 7) = the e4m3 value times 2^-8 exactly (subnormals included); the factor 2^8 and the
  per-channel K scale are folded into q (fp32, then fp16), the per-channel V scale is applied to the fp32 accumulator;
  fp16 x fp16 tensor-core dots with fp32 accumulation (the bf16 kernel uses bf16 dots).
  FlashInfer (--bf16_attn fi / fi_force, R = 0 only; experiments/39_fi_e2e): BatchDecodeWithPagedKVCacheWrapper with
  kv_data_type float8_e4m3fn, page 64 over buf (fi_capable); q (bf16) gets the K scale folded in by append_q8 and the
  output is multiplied by the V scale.
tau view (reference_kv): {"kind": "fp8kv", "scale": "cal" | "one", "R": R} -> specrq.tau.views Fp8View (same scales from
  the prefill positions, same e4m3 rounding of the bf16-rounded K / V; R = 0: the draft's own in-round K / V e4m3 too).
memory_bytes: the e4m3 copy and the scales. They are extra memory: the target keeps its bf16 KV.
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

E4MAX = 448.0
NAME_RE = re.compile(r"fp8kv(s1)?(?:\+r(\d+))?")


# ------------------------------------------------------------------------------------------------------------ kernels
@triton.jit
def _to_e4m3(x):
    """fp32 -> e4m3fn byte (uint8), saturating at +-448, round to nearest even (= torch's float8_e4m3fn cast of the
    clamped value). Normal range (|x| >= 2^-6): RNE on the fp32 bits at 3 mantissa bits; subnormals: rint(|x| 2^9)."""
    x = tl.minimum(tl.maximum(x, -448.0), 448.0)
    bits = x.to(tl.int32, bitcast=True)
    sgn = ((bits >> 31) & 1) << 7
    a = tl.abs(x)
    ab = a.to(tl.int32, bitcast=True)
    r = ab + 0x7FFFF + ((ab >> 20) & 1)
    nrm = ((((r >> 23) & 0xFF) - 120) << 3) | ((r >> 20) & 7)
    sub = libdevice.rint(a * 512.0).to(tl.int32)
    byte = tl.where(a < 0.015625, sub, nrm) | sgn
    return byte.to(tl.uint8)


@triton.jit
def _deq16(b8):
    """e4m3 bytes -> fp16 values equal to the e4m3 value times 2^-8 (exact, subnormals included)"""
    b = b8.to(tl.int32)
    h = ((b & 0x80) << 8) | ((b & 0x7F) << 7)
    return h.to(tl.int16).to(tl.float16, bitcast=True)


@triton.jit
def _q8_rows(SRC, DST, SC, LO, CNT, s_lk, s_b, s_h, s_t, B: tl.constexpr, HKV: tl.constexpr, D: tl.constexpr,
             BT: tl.constexpr):
    """e4m3 copy of rows [LO[b], LO[b] + CNT[b]) of SRC (bf16 [NL, 2, B, Hkv, T, D]) into DST (uint8, same strides),
    x / SC[l, kv, b, h, :]. Grid (NL * 2 * B * Hkv, cdiv(max CNT, BT))."""
    pid = tl.program_id(0)
    h = pid % HKV
    b = (pid // HKV) % B
    lk = pid // (HKV * B)
    lo = tl.load(LO + b)
    cnt = tl.load(CNT + b)
    t = tl.program_id(1) * BT + tl.arange(0, BT)
    dd = tl.arange(0, D)
    msk = (t < cnt)[:, None]
    off = lk.to(tl.int64) * s_lk + b.to(tl.int64) * s_b + h * s_h + (lo + t)[:, None].to(tl.int64) * s_t + dd[None, :]
    sc = tl.load(SC + (lk * B + b) * HKV * D + h * D + dd)
    x = tl.math.div_rn(tl.load(SRC + off, mask=msk, other=0.0).to(tl.float32), sc[None, :])  # IEEE division (= torch)
    tl.store(DST + off, _to_e4m3(x), mask=msk)


@triton.jit
def _append8(QKV, BUF, SC, QO, INVF, QPOS, sq_r, s_kv, s_b, s_h, s_t, sc_kv, qk_scale, HKV: tl.constexpr,
             HQ: tl.constexpr, M: tl.constexpr, G: tl.constexpr, D: tl.constexpr):
    """program (row r = b * M + m, kv-head h, z): z 0 / 1 = RoPE'd K (at QPOS[b] + m) / V of the new row as e4m3 bytes
    x / SC[kv, b, h, :] into BUF[kv, b, h, QPOS[b] + m] (= kern._append's arithmetic, then the e4m3 cast); z 2 (only when
    launched with 3 z-programs: the FlashInfer path) = the G rotated q heads of kv-head h times qk_scale times
    SC[0, b, h, :] -> QO [B * M, HQ * D] bf16 (the K scale folded into q)."""
    r = tl.program_id(0)
    h = tl.program_id(1)
    kv = tl.program_id(2)
    b = r // M
    pos = tl.load(QPOS + b) + r % M
    dd = tl.arange(0, D)
    if kv < 2:
        src = QKV + r * sq_r + (HQ + kv * HKV + h) * D
        x = tl.load(src + dd).to(tl.float32)
        xp = tl.load(src + (dd + D // 2) % D).to(tl.float32)
        ang = pos.to(tl.float32) * tl.load(INVF + dd % (D // 2))
        isk = (kv == 0).to(tl.float32)
        sgn = tl.where(dd < D // 2, -1.0, 1.0)
        x = x * (isk * tl.cos(ang) + (1.0 - isk)) + isk * sgn * xp * tl.sin(ang)
        x = x.to(tl.bfloat16).to(tl.float32)  # the bf16 value the target cache would hold (tau view: bf16-rounded KV)
        sc = tl.load(SC + kv * sc_kv + (b * HKV + h) * D + dd)
        tl.store(BUF + kv * s_kv + b * s_b + h * s_h + pos * s_t + dd, _to_e4m3(tl.math.div_rn(x, sc)))
    else:
        gg = tl.arange(0, G)
        qrow = QKV + r * sq_r + (h * G + gg)[:, None] * D
        q = tl.load(qrow + dd[None, :]).to(tl.float32)
        qp = tl.load(qrow + ((dd + D // 2) % D)[None, :]).to(tl.float32)
        f = tl.load(INVF + (dd % (D // 2)))
        qang = pos.to(tl.float32) * f[None, :]
        qsgn = tl.where(dd < D // 2, -1.0, 1.0)
        qr = (q * tl.cos(qang) + qsgn[None, :] * qp * tl.sin(qang)) * qk_scale
        ks = tl.load(SC + (b * HKV + h) * D + dd)
        tl.store(QO + (r * HQ + h * G + gg)[:, None] * D + dd[None, :], (qr * ks[None, :]).to(tl.bfloat16))


@triton.jit
def _f8_partial(QKV, KC, VC, KS, VS, INVF, OP, MP, LP, LO, HI, QPOS, chunk, qk_scale, sq_r, s_b, s_h, s_t, SPT, OFF,
                HKV: tl.constexpr, G: tl.constexpr, M: tl.constexpr, BM: tl.constexpr, D: tl.constexpr,
                BN: tl.constexpr):
    """= kern._bf_partial (no index list) over e4m3 rows [LO[b], HI[b]) of KC / VC (uint8 [B, Hkv, T, D]); KS / VS
    [B, Hkv, D] fp32 = 256 x the K / V dequant scales (the 2^-8 of _deq16 folded in)"""
    bh = tl.program_id(0)
    sp = tl.program_id(1)
    b = bh // HKV
    h = bh % HKV
    lo = tl.load(LO + b)
    hi = tl.load(HI + b)
    qpos = tl.load(QPOS + b)
    nv = hi - lo
    rows = tl.arange(0, BM)
    rm = rows // G
    rg = rows % G
    rvalid = rows < G * M
    dd = tl.arange(0, D)
    qrow = QKV + (b * M + rm)[:, None] * sq_r + (h * G + rg)[:, None] * D
    q = tl.load(qrow + dd[None, :], mask=rvalid[:, None], other=0.0).to(tl.float32)
    qp = tl.load(qrow + ((dd + D // 2) % D)[None, :], mask=rvalid[:, None], other=0.0).to(tl.float32)
    f = tl.load(INVF + (dd % (D // 2)))
    ang = (qpos + rm).to(tl.float32)[:, None] * f[None, :]
    sgn = tl.where(dd < D // 2, -1.0, 1.0)
    ks = tl.load(KS + bh * D + dd)
    q = ((q * tl.cos(ang) + sgn[None, :] * qp * tl.sin(ang)) * qk_scale * ks[None, :]).to(tl.float16)
    lim = qpos + rm
    start = sp * chunk
    end = tl.minimum(start + chunk, nv)
    m_i = tl.full([BM], float("-inf"), dtype=tl.float32)
    l_i = tl.zeros([BM], dtype=tl.float32)
    acc = tl.zeros([BM, D], dtype=tl.float32)
    kb = KC + b * s_b + h * s_h
    vb = VC + b * s_b + h * s_h
    for t0 in range(start, end, BN):
        v = t0 + tl.arange(0, BN)
        vm = v < end
        pos = lo + v
        k = _deq16(tl.load(kb + pos[:, None] * s_t + dd[None, :], mask=vm[:, None], other=0))
        s = tl.dot(q, tl.trans(k))
        s = tl.where((pos[None, :] <= lim[:, None]) & vm[None, :], s, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(s, 1))
        m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
        alpha = tl.exp2(m_i - m_safe)
        p = tl.exp2(s - m_safe[:, None])
        l_i = l_i * alpha + tl.sum(p, 1)
        vv = _deq16(tl.load(vb + pos[:, None] * s_t + dd[None, :], mask=vm[:, None], other=0))
        acc = acc * alpha[:, None] + tl.dot(p.to(tl.float16), vv)
        m_i = m_new
    acc = acc * tl.load(VS + bh * D + dd)[None, :]
    o = (bh * SPT + OFF + sp) * BM + rows
    tl.store(OP + o[:, None] * D + dd[None, :], acc)
    tl.store(MP + o, m_i)
    tl.store(LP + o, l_i)


def q8_rows(src, dst, sc, lo, cnt, nmax, BT=64):
    """e4m3 copy (all layers, K and V) of rows [lo[b], lo[b] + cnt[b]); lo / cnt int32 [B]; nmax >= max(cnt)"""
    nl, two, B, hkv, Tt, Dd = src.shape
    assert src.is_contiguous() and dst.is_contiguous() and dst.shape == src.shape and src.stride(0) == 2 * src.stride(1)
    _q8_rows[(nl * 2 * B * hkv, triton.cdiv(nmax, BT))](src, dst, sc, lo, cnt, src.stride(1), src.stride(2),
                                                        src.stride(3), src.stride(4), B=B, HKV=hkv, D=Dd, BT=BT,
                                                        num_warps=4)


def append8(qkv, buf_l, sc_l, inv, qpos, M, Hq, qo=None, qk_scale=None):
    """K / V of the M new rows per sequence as e4m3 into buf_l [2, B, Hkv, T, D] at qpos + m (scales sc_l [2, B, Hkv, D]);
    qo given: also the rotated, qk_scale x K-scale folded bf16 q of every head into qo [B * M, Hq * D] (FlashInfer)"""
    _, B, hkv, Tt, Dd = buf_l.shape
    _append8[(qkv.shape[0], hkv, 2 if qo is None else 3)](
        qkv, buf_l, sc_l, qkv if qo is None else qo, inv, qpos, qkv.stride(0), buf_l.stride(0), buf_l.stride(1),
        buf_l.stride(2), buf_l.stride(3), sc_l.stride(0), 1.0 if qk_scale is None else qk_scale, HKV=hkv, HQ=Hq, M=M,
        G=Hq // hkv, D=Dd, num_warps=1)


def f8_partial(qkv, kc, vc, ks, vs, inv, ws, spt, off, splits, chunk, lo, hi, qpos, M, G, BN=64):
    B, Hkv, Tt, Dd = kc.shape
    OP, MP, LP, BM = ws
    _f8_partial[(B * Hkv, splits)](qkv, kc, vc, ks, vs, inv, OP, MP, LP, lo, hi, qpos, chunk, Dd ** -0.5 * EK.LOG2E,
                                   qkv.stride(0), kc.stride(0), kc.stride(1), kc.stride(2), spt, off, HKV=Hkv, G=G, M=M,
                                   BM=BM, D=Dd, BN=BN, num_warps=4, num_stages=1)
    # num_stages 1 always: with software pipelining (--draft_stages 3) Triton 3.0 aborts on this kernel ('LLVM ERROR:
    # mma16816 data type not supported', the uint8 -> int16 -> fp16 bitcast operand of the dot), 4090 and A100


# ------------------------------------------------------------------------------------------------------------ backend
class Fp8Step(Step):
    def __init__(self, be, M, m0, plan):
        m, st = be.m, be.st
        self.m, self.st, self.M, self.m0, self.d = m, st, M, m0, be
        B, hkv = st.B, m.hkv
        dev = "cuda"
        self.qpos = torch.zeros(B, dtype=torch.int32, device=dev)
        self.hi8 = torch.zeros(B, dtype=torch.int32, device=dev)  # R > 0: also the start of the bf16 window
        self.bhi = torch.zeros(B, dtype=torch.int32, device=dev)
        self.blo = self.hi8
        self.vhi = torch.zeros(B * hkv, dtype=torch.int32, device=dev)
        self.out = torch.empty(B * M, m.hq * D, dtype=torch.bfloat16, device=dev)
        self.plan = plan  # ((fp8 splits, chunk), (bf16 window splits, chunk) or None); FlashInfer: ((0, 0), None)
        (s8, _), wb = plan
        self.spt = max(1, s8 + (wb[0] if wb else 0))
        self.ws = EK.workspace(B, hkv, m.G, M, self.spt)

    def _prep(self):
        R = self.d.R
        if R:
            torch.add(self.qpos, 1 - R, out=self.hi8)
            self.hi8.clamp_(min=SINKS)
            torch.add(self.qpos, self.M, out=self.bhi)
        else:
            torch.add(self.qpos, self.M, out=self.hi8)

    def attend(self, qkv, l):
        m, st, d, M = self.m, self.st, self.d, self.M
        (s8, c8), wb = self.plan
        if d.R:
            tcl = st.tc[l]
            EK.append_kv(qkv, tcl, m.inv, self.qpos, M, m.hq)
        else:
            append8(qkv, d.buf[l], d.sc[l], m.inv, self.qpos, M, m.hq)
        f8_partial(qkv, d.buf[l, 0], d.buf[l, 1], d.eff[l, 0], d.eff[l, 1], m.inv, self.ws, self.spt, 0, s8, c8,
                   d.lo8, self.hi8, self.qpos, M, m.G)
        if d.R:
            bs, bch = wb
            EK.bf_partial(qkv, tcl[0], tcl[1], m.inv, self.ws, self.spt, s8, bs, bch, self.blo, self.bhi, self.qpos,
                          M, m.G, d.sidx, d.snid)
        return EK.combine(self.ws, self.spt, self.out, st.B, m.hkv, m.G, M)


class Fp8KV(AttentionBackend):
    """fp8kv[s1][+r<R>] (module doc)"""
    kind = "fp8kv"

    def __init__(self, name, m, st, cb=None):
        super().__init__(name, m, st, cb)
        g = NAME_RE.fullmatch(name)
        self.scale = "one" if g.group(1) else "cal"
        self.R = int(g.group(2)) if g.group(2) else 0
        self.fi_capable = self.R == 0  # experiments/39_fi_e2e: FlashInfer fp8 decode, page 64 over buf

    @classmethod
    def matches(cls, name):
        return NAME_RE.fullmatch(name) is not None

    def _alloc(self):
        st, hkv, dev = self.st, self.m.hkv, "cuda"
        B = st.B
        self.T8 = st.T
        self.buf = torch.zeros(NL, 2, B, hkv, st.T, D, dtype=torch.uint8, device=dev)
        self.sc = torch.ones(NL, 2, B, hkv, D, dtype=torch.float32, device=dev)  # dequant scale: x ~ e4m3 * sc
        self.eff = torch.empty_like(self.sc)  # 256 sc (kernel)
        self.lo8 = torch.full((B,), SINKS if self.R else 0, dtype=torch.int32, device=dev)
        self.cnt_p = torch.tensor(st.P_list, dtype=torch.int32, device=dev)
        self.zero = torch.zeros(B, dtype=torch.int32, device=dev)
        if self.R:
            self.sidx = torch.arange(SINKS, dtype=torch.int32, device=dev).repeat(B, hkv, 1).contiguous()
            self.snid = torch.full((B * hkv,), SINKS, dtype=torch.int32, device=dev)

    @torch.no_grad()
    def build(self, tc, qlast):
        """scales from the prefill KV of every sequence (calibrated mode), then the e4m3 copy of positions [0, P_b)"""
        if not hasattr(self, "buf"):
            self._alloc()
        st = self.st
        if self.scale == "cal":
            for l in range(NL):
                for b, P in enumerate(st.P_list):
                    am = tc[l, :, b, :, :P].abs().amax(2).float()  # [2, Hkv, D]
                    self.sc[l, :, b] = (am / E4MAX).clamp_(min=2.0 ** -30)
        torch.mul(self.sc, 256.0, out=self.eff)
        q8_rows(tc, self.buf, self.sc, self.zero, self.cnt_p, st.Pmax)

    def on_round(self, st, gamma):
        """e4m3 of the gamma + 1 verified positions [old_len, old_len + gamma] from the target cache"""
        G1 = gamma + 1
        cnt = torch.full((st.B,), G1, dtype=torch.int32, device="cuda")
        tc, buf, sc = st.tc, self.buf, self.sc
        BT = max(16, triton.next_power_of_2(G1))

        def enc_fn():
            q8_rows(tc, buf, sc, st.old_len, cnt, G1, BT=BT)
        return enc_fn

    def free(self):
        for k in ("buf", "sc", "eff", "lo8", "cnt_p", "zero", "sidx", "snid"):
            if hasattr(self, k):
                delattr(self, k)

    def step(self, M, m0=0, plan=None):
        return Fp8Step(self, M, m0, plan)

    def nv_max(self, st):
        return (self.R + SINKS + 2 * (st.cap - st.gen), st.T) if self.R else (0, st.T)

    def tune(self, M, timeit):
        """fp8 partial: split candidates of the bf16 kernel (program-count targets, + the --bf16_wave_chunks ones) over
        the longest fp8 range (st.T); R > 0: then the window partial over R + 16 + 2 gamma_max positions"""
        st = self.st
        B, hkv = st.B, self.m.hkv
        nb, n8 = self.nv_max(st)
        c8 = T.bf_candidates(B, hkv, n8)
        if T.BF_WAVE:
            c8 = sorted(set(c8) | set(T.bf_wave_candidates(B, hkv, n8)["cands"]))
        res = {}
        if self.R:
            cw = sorted({T.split_plan(B, hkv, nb, 64, tp) for tp in (64, 128, 256)})
            best = T.search(c8, cw, cw[0], timeit, res, True)
        else:
            best = T.search(c8, [None], None, timeit, res, False)
        return best[1], {"attn_ms": best[0], "candidates": res, "fp8_cands": c8}

    def memory_bytes(self):
        return {"fp8_kv": tbytes(getattr(self, "buf", None)),
                "fp8_scales": tbytes(getattr(self, "sc", None), getattr(self, "eff", None))}

    def describe(self):
        return {"name": self.name, "kind": self.kind, "scale": self.scale, "R": self.R,
                "window": (f"e4m3 copy of every position [0, qpos] incl. the draft's own tokens (no bf16 part)" if not self.R
                           else f"e4m3 [16, qpos + 1 - {self.R}) + bf16 sinks [0, 16) and window [qpos + 1 - {self.R}, "
                           "qpos] from the target cache"),
                "scales": ("per (layer, K/V, seq, kv-head, channel) absmax of the prompt KV / 448" if self.scale == "cal"
                           else "1.0 (vLLM default)"),
                "attn": "ours: Triton e4m3 -> fp16 software dequant (_f8_partial); --bf16_attn: FlashInfer fp8 decode "
                        "(R = 0)"}

    @classmethod
    def reference_kv(cls, name):
        g = NAME_RE.fullmatch(name)
        return {"kind": "fp8kv", "scale": "one" if g.group(1) else "cal", "R": int(g.group(2)) if g.group(2) else 0}
