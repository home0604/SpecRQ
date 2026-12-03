"""E7 K1: KIVI decode attention tuned for H200 (new code; experiments/26_magicvq/kivi_attn.py is not modified).

Storage (same layout as kivi_attn.KIVICache, plus a group option):
  K codes uint8 [B, H, T, D*b/8], element c = (8/b)*byte + j (code j in bits [b*j, b*j+b) of the byte)
  K scale / zero fp16 [B, H, T/GK, D]   (per channel, per group of GK tokens; GK 32 = kivi_attn, GK 128 = 2.25 bit)
  V codes uint8 [B, H, T, D*b/8], V scale / zero fp16 [B, H, T, D/GV] (per token, per group of GV channels)
Kernel: flash-decoding split-K, same partial workspace (O, m, l; exp2 domain) as kivi_attn, merged by kvq _attn_combine.
Knobs (constexpr):
  SPLITJ  0 = unpack to [BN, D] by join + reshape (kivi_attn); 1 = no reshape: code j of every byte is a [BN, D/PER] tile
          whose columns are channels PER*w + j, so q (RoPE per strided channel set), scales and the output are indexed
          with the same stride and the dot runs PER times over D/PER channels
  CONV    0 = int -> fp16 cvt (I2F); 1 = magic number: (code | 0x6400) bitcast fp16 = 1024 + code, minus 1024 (no I2F),
          written in Triton ops; 2 = the same as inline PTX on 4 bytes per register (prmt + sub.f16x2, Marlin-style)
  KFOLD   1 = K scale folded into q per group (s = (q*s_g) . codes + q . z_g), needs BN <= GK; 0 = dequant K per element
  VFOLD   1 = V scale folded into p (GV == D: one scale / zero per token), 0 = dequant V per element
  SWAP    1 = _kivi_s: scores transposed (tokens on the mma M side, dequantised K = A operand), one code load per
          plane j (single-use load -> unpack -> dot chains)
  BN token tile, num_warps, num_stages, splits.
"""
from __future__ import annotations

import torch
import triton
import triton.language as tl

import specrq.kvq.kernels as K


class KIVICacheG:
    def __init__(self, n_layers, B, Hkv, T, bits, gk=32, gv=32, D=128, device="cuda", gen=None):
        assert bits in (2, 4) and T % gk == 0 and D % gv == 0
        self.n_layers, self.B, self.Hkv, self.T, self.D, self.bits, self.gk, self.gv = n_layers, B, Hkv, T, D, bits, gk, gv
        W = D * bits // 8
        mk = lambda *s: torch.randint(0, 256, s, dtype=torch.uint8, device=device, generator=gen)  # noqa: E731
        sc = lambda *s: (torch.rand(*s, device=device, generator=gen) * 0.1 + 0.01).half()  # noqa: E731
        self.kc = [mk(B, Hkv, T, W) for _ in range(n_layers)]
        self.vc = [mk(B, Hkv, T, W) for _ in range(n_layers)]
        self.ks = [sc(B, Hkv, T // gk, D) for _ in range(n_layers)]
        self.kz = [sc(B, Hkv, T // gk, D) for _ in range(n_layers)]
        self.vs = [sc(B, Hkv, T, D // gv) for _ in range(n_layers)]
        self.vz = [sc(B, Hkv, T, D // gv) for _ in range(n_layers)]

    def bytes_per_token_head(self):
        """K + V bytes per token per kv head (codes + fp16 scale / zero)."""
        return 2 * self.D * self.bits / 8 + 2 * 2 * self.D / self.gk + 2 * 2 * self.D / self.gv


def bytes_per_token_head(bits, gk, gv, D=128):
    return 2 * D * bits / 8 + 2 * 2 * D / gk + 2 * 2 * D / gv


# magic-number unpack (CONV 2): $2 = 4 code bytes; code j of byte i -> fp16 1024 + c by prmt with 0x64 high bytes, then
# minus 1024 (sub.f16x2): exact for c < 1024
_ASM = ("{{.reg .b32 t, h, m; shr.b32 t, $2, {0}; and.b32 t, t, {1}; mov.b32 h, 0x64646464; mov.b32 m, 0x64006400; "
        "prmt.b32 $0, t, h, 0x5140; prmt.b32 $1, t, h, 0x7362; sub.f16x2 $0, $0, m; sub.f16x2 $1, $1, m;}}")
_A20 = tl.constexpr(_ASM.format(0, "0x03030303"))
_A22 = tl.constexpr(_ASM.format(2, "0x03030303"))
_A24 = tl.constexpr(_ASM.format(4, "0x03030303"))
_A26 = tl.constexpr(_ASM.format(6, "0x03030303"))
_A40 = tl.constexpr(_ASM.format(0, "0x0f0f0f0f"))
_A44 = tl.constexpr(_ASM.format(4, "0x0f0f0f0f"))


@triton.jit
def _codes(x, J: tl.constexpr, BITS: tl.constexpr, CONV: tl.constexpr):
    """x uint8 [.., W] -> fp16 code j of every byte."""
    L: tl.constexpr = (1 << BITS) - 1
    if CONV == 2:  # 4 bytes per 32-bit register: shift + mask, 2 prmt (0x64 high bytes), 2 sub.f16x2 = 6 instr / 4 codes
        SH: tl.constexpr = BITS * J
        if BITS == 2:
            if SH == 0:
                return tl.inline_asm_elementwise(_A20, "=r,=r,r", [x], dtype=tl.float16, is_pure=True, pack=4)
            elif SH == 2:
                return tl.inline_asm_elementwise(_A22, "=r,=r,r", [x], dtype=tl.float16, is_pure=True, pack=4)
            elif SH == 4:
                return tl.inline_asm_elementwise(_A24, "=r,=r,r", [x], dtype=tl.float16, is_pure=True, pack=4)
            else:
                return tl.inline_asm_elementwise(_A26, "=r,=r,r", [x], dtype=tl.float16, is_pure=True, pack=4)
        else:
            if SH == 0:
                return tl.inline_asm_elementwise(_A40, "=r,=r,r", [x], dtype=tl.float16, is_pure=True, pack=4)
            else:
                return tl.inline_asm_elementwise(_A44, "=r,=r,r", [x], dtype=tl.float16, is_pure=True, pack=4)
    c = (x >> (BITS * J)) & L
    if CONV == 0:
        return c.to(tl.float16)
    else:
        return ((c.to(tl.int32) | 0x6400).to(tl.int16)).to(tl.float16, bitcast=True) - tl.full([1, 1], 1024.0, tl.float16)


@triton.jit
def _unpack_join(x, BN: tl.constexpr, D: tl.constexpr, BITS: tl.constexpr, CONV: tl.constexpr):
    """kivi_attn layout: x uint8 [BN, D*BITS/8] -> fp16 [BN, D]."""
    if BITS == 4:
        return tl.reshape(tl.join(_codes(x, 0, BITS, CONV), _codes(x, 1, BITS, CONV)), (BN, D))
    else:
        a0 = _codes(x, 0, BITS, CONV)
        a1 = _codes(x, 1, BITS, CONV)
        a2 = _codes(x, 2, BITS, CONV)
        a3 = _codes(x, 3, BITS, CONV)
        return tl.reshape(tl.join(tl.join(a0, a2), tl.join(a1, a3)), (BN, D))


@triton.jit
def _rope_q(qrow, INVF, ctx, rm, rvalid, c, D: tl.constexpr):
    """RoPE'd q at channel set c (any 1-D index), rounded to bf16 (as kivi_attn / ref_attention), returned fp32."""
    q = tl.load(qrow + c[None, :], mask=rvalid[:, None], other=0.0).to(tl.float32)
    qp = tl.load(qrow + ((c + D // 2) % D)[None, :], mask=rvalid[:, None], other=0.0).to(tl.float32)
    f = tl.load(INVF + (c % (D // 2)))
    ang = (ctx + rm).to(tl.float32)[:, None] * f[None, :]
    sgn = tl.where(c < D // 2, -1.0, 1.0)
    return (q * tl.cos(ang) + sgn[None, :] * qp * tl.sin(ang)).to(tl.bfloat16).to(tl.float32)


@triton.jit
def _k_dot(s, q, kx, ksp, kzp, offs, tm, c, J: tl.constexpr, BITS: tl.constexpr, CONV: tl.constexpr,
           KFOLD: tl.constexpr, KROW: tl.constexpr, GK: tl.constexpr, D: tl.constexpr):
    """s += q . k_j^T over the channel set c (column w of kx's code j = channel c[w])."""
    a = _codes(kx, J, BITS, CONV)
    if KROW:  # one K group in the tile
        ksc = tl.load(ksp + c).to(tl.float32)
        kzr = tl.load(kzp + c).to(tl.float32)
        if KFOLD:
            s += tl.dot((q * ksc[None, :]).to(tl.float16), tl.trans(a)) + tl.sum(q * kzr[None, :], 1)[:, None]
        else:
            k = a * ksc[None, :].to(tl.float16) + kzr[None, :].to(tl.float16)
            s += tl.dot(q.to(tl.float16), tl.trans(k))
    else:
        gi = (offs // GK)[:, None] * D + c[None, :]
        ksc = tl.load(ksp + gi, mask=tm[:, None], other=0.0)
        kzr = tl.load(kzp + gi, mask=tm[:, None], other=0.0)
        k = a * ksc + kzr
        s += tl.dot(q.to(tl.float16), tl.trans(k))
    return s


@triton.jit
def _v_dot(acc, p16, vx, vsp, vzp, offs, tm, c, J: tl.constexpr, BITS: tl.constexpr, CONV: tl.constexpr,
           VFOLD: tl.constexpr, GV: tl.constexpr, NGV: tl.constexpr):
    a = _codes(vx, J, BITS, CONV)
    if VFOLD:  # p16 already carries the per-token scale
        return acc + tl.dot(p16, a)
    else:
        gi = offs[:, None] * NGV + (c // GV)[None, :]
        vsc = tl.load(vsp + gi, mask=tm[:, None], other=0.0)
        vzr = tl.load(vzp + gi, mask=tm[:, None], other=0.0)
        return acc + tl.dot(p16, a * vsc + vzr)


@triton.jit
def _kivi_h(QKV, KC, VC, KS, KZ, VS, VZ, INVF, OP, MP, LP, ctx, chunk, qk_scale, sq_r, SPLITS, T,
            HKV: tl.constexpr, G: tl.constexpr, M: tl.constexpr, BM: tl.constexpr, D: tl.constexpr,
            BITS: tl.constexpr, BN: tl.constexpr, GK: tl.constexpr, GV: tl.constexpr, SPLITJ: tl.constexpr,
            CONV: tl.constexpr, KFOLD: tl.constexpr, VFOLD: tl.constexpr):
    bh = tl.program_id(0)
    sp = tl.program_id(1)
    b = bh // HKV
    h = bh % HKV
    n = ctx + M
    PER: tl.constexpr = 8 // BITS
    W: tl.constexpr = D // PER
    NGV: tl.constexpr = D // GV
    KROW: tl.constexpr = BN <= GK
    rows = tl.arange(0, BM)
    rm = rows // G
    rg = rows % G
    rvalid = rows < G * M
    qrow = QKV + (b * M + rm)[:, None] * sq_r + (h * G + rg)[:, None] * D
    lim = ctx + rm
    start = sp * chunk
    end = tl.minimum(start + chunk, n)
    ww = tl.arange(0, W)
    kc0 = KC + bh.to(tl.int64) * T * W
    vc0 = VC + bh.to(tl.int64) * T * W
    ks0 = KS + bh.to(tl.int64) * (T // GK) * D
    kz0 = KZ + bh.to(tl.int64) * (T // GK) * D
    vs0 = VS + bh.to(tl.int64) * T * NGV
    vz0 = VZ + bh.to(tl.int64) * T * NGV
    m_i = tl.full([BM], float("-inf"), dtype=tl.float32)
    l_i = tl.zeros([BM], dtype=tl.float32)
    if SPLITJ:
        c0 = ww * PER
        c1 = ww * PER + 1
        c2 = ww * PER + 2
        c3 = ww * PER + 3
        q0 = _rope_q(qrow, INVF, ctx, rm, rvalid, c0, D) * qk_scale
        q1 = _rope_q(qrow, INVF, ctx, rm, rvalid, c1, D) * qk_scale
        if PER == 4:
            q2 = _rope_q(qrow, INVF, ctx, rm, rvalid, c2, D) * qk_scale
            q3 = _rope_q(qrow, INVF, ctx, rm, rvalid, c3, D) * qk_scale
        else:
            q2 = q0
            q3 = q0
        a0 = tl.zeros([BM, W], dtype=tl.float32)
        a1 = tl.zeros([BM, W], dtype=tl.float32)
        a2 = tl.zeros([BM, W], dtype=tl.float32)
        a3 = tl.zeros([BM, W], dtype=tl.float32)
    else:
        dd = tl.arange(0, D)
        q = _rope_q(qrow, INVF, ctx, rm, rvalid, dd, D) * qk_scale
        acc = tl.zeros([BM, D], dtype=tl.float32)
    zacc = tl.zeros([BM], dtype=tl.float32)
    for t0 in range(start, end, BN):
        offs = t0 + tl.arange(0, BN)
        tm = offs < end
        kx = tl.load(kc0 + offs[:, None] * W + ww[None, :], mask=tm[:, None], other=0)
        if KROW:
            ksp = ks0 + (t0 // GK) * D
            kzp = kz0 + (t0 // GK) * D
        else:
            ksp = ks0
            kzp = kz0
        s = tl.zeros([BM, BN], dtype=tl.float32)
        if SPLITJ:
            s = _k_dot(s, q0, kx, ksp, kzp, offs, tm, c0, 0, BITS, CONV, KFOLD, KROW, GK, D)
            s = _k_dot(s, q1, kx, ksp, kzp, offs, tm, c1, 1, BITS, CONV, KFOLD, KROW, GK, D)
            if PER == 4:
                s = _k_dot(s, q2, kx, ksp, kzp, offs, tm, c2, 2, BITS, CONV, KFOLD, KROW, GK, D)
                s = _k_dot(s, q3, kx, ksp, kzp, offs, tm, c3, 3, BITS, CONV, KFOLD, KROW, GK, D)
        else:
            k = _unpack_join(kx, BN, D, BITS, CONV)
            if KROW:
                ksc = tl.load(ksp + dd).to(tl.float32)
                kzr = tl.load(kzp + dd).to(tl.float32)
                if KFOLD:
                    s = tl.dot((q * ksc[None, :]).to(tl.float16), tl.trans(k)) + tl.sum(q * kzr[None, :], 1)[:, None]
                else:
                    k = k * ksc[None, :].to(tl.float16) + kzr[None, :].to(tl.float16)
                    s = tl.dot(q.to(tl.float16), tl.trans(k))
            else:
                gi = (offs // GK)[:, None] * D + dd[None, :]
                k = k * tl.load(ksp + gi, mask=tm[:, None], other=0.0) + tl.load(kzp + gi, mask=tm[:, None], other=0.0)
                s = tl.dot(q.to(tl.float16), tl.trans(k))
        s = tl.where((offs[None, :] <= lim[:, None]) & tm[None, :], s, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(s, 1))
        m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
        alpha = tl.exp2(m_i - m_safe)
        p = tl.exp2(s - m_safe[:, None])
        l_i = l_i * alpha + tl.sum(p, 1)
        vx = tl.load(vc0 + offs[:, None] * W + ww[None, :], mask=tm[:, None], other=0)
        if VFOLD:
            vsc = tl.load(vs0 + offs, mask=tm, other=0.0).to(tl.float32)
            vzr = tl.load(vz0 + offs, mask=tm, other=0.0).to(tl.float32)
            zacc = zacc * alpha + tl.sum(p * vzr[None, :], 1)
            p16 = (p * vsc[None, :]).to(tl.float16)
        else:
            p16 = p.to(tl.float16)
        if SPLITJ:
            a0 = _v_dot(a0 * alpha[:, None], p16, vx, vs0, vz0, offs, tm, c0, 0, BITS, CONV, VFOLD, GV, NGV)
            a1 = _v_dot(a1 * alpha[:, None], p16, vx, vs0, vz0, offs, tm, c1, 1, BITS, CONV, VFOLD, GV, NGV)
            if PER == 4:
                a2 = _v_dot(a2 * alpha[:, None], p16, vx, vs0, vz0, offs, tm, c2, 2, BITS, CONV, VFOLD, GV, NGV)
                a3 = _v_dot(a3 * alpha[:, None], p16, vx, vs0, vz0, offs, tm, c3, 3, BITS, CONV, VFOLD, GV, NGV)
        else:
            v = _unpack_join(vx, BN, D, BITS, CONV)
            if not VFOLD:
                gi = offs[:, None] * NGV + (dd // GV)[None, :]
                v = v * tl.load(vs0 + gi, mask=tm[:, None], other=0.0) + tl.load(vz0 + gi, mask=tm[:, None], other=0.0)
            acc = acc * alpha[:, None] + tl.dot(p16, v)
        m_i = m_new
    o = (bh * SPLITS + sp) * BM + rows
    if SPLITJ:
        tl.store(OP + o[:, None] * D + c0[None, :], a0 + zacc[:, None])
        tl.store(OP + o[:, None] * D + c1[None, :], a1 + zacc[:, None])
        if PER == 4:
            tl.store(OP + o[:, None] * D + c2[None, :], a2 + zacc[:, None])
            tl.store(OP + o[:, None] * D + c3[None, :], a3 + zacc[:, None])
    else:
        tl.store(OP + o[:, None] * D + dd[None, :], acc + zacc[:, None])
    tl.store(MP + o, m_i)
    tl.store(LP + o, l_i)


@triton.jit
def _s_plane(sT, q, kc0, ksp, kzp, offs, tm, ww, c, J: tl.constexpr, W: tl.constexpr, BITS: tl.constexpr,
             CONV: tl.constexpr, KFOLD: tl.constexpr, KROW: tl.constexpr, GK: tl.constexpr, D: tl.constexpr):
    """sT [BN, BM] += codes_j [BN, W] @ (q_j * s)^T: the dequantised operand is A (row = token, K-dim = channel);
    its own load (one use per load, so Triton can hoist the dot-operand conversion above the unpack)."""
    kx = tl.load(kc0 + offs[:, None] * W + ww[None, :], mask=tm[:, None], other=0)
    a = _codes(kx, J, BITS, CONV)
    if KROW:
        ksc = tl.load(ksp + c).to(tl.float32)
        kzr = tl.load(kzp + c).to(tl.float32)
        if KFOLD:
            sT += tl.dot(a, tl.trans((q * ksc[None, :]).to(tl.float16))) + tl.sum(q * kzr[None, :], 1)[None, :]
        else:
            k = a * ksc[None, :].to(tl.float16) + kzr[None, :].to(tl.float16)
            sT += tl.dot(k, tl.trans(q.to(tl.float16)))
    else:
        gi = (offs // GK)[:, None] * D + c[None, :]
        k = a * tl.load(ksp + gi, mask=tm[:, None], other=0.0) + tl.load(kzp + gi, mask=tm[:, None], other=0.0)
        sT += tl.dot(k, tl.trans(q.to(tl.float16)))
    return sT


@triton.jit
def _o_plane(acc, p16, vc0, vsp, vzp, offs, tm, ww, c, J: tl.constexpr, W: tl.constexpr, BITS: tl.constexpr,
             CONV: tl.constexpr, VFOLD: tl.constexpr, GV: tl.constexpr, NGV: tl.constexpr):
    vx = tl.load(vc0 + offs[:, None] * W + ww[None, :], mask=tm[:, None], other=0)
    a = _codes(vx, J, BITS, CONV)
    if VFOLD:
        return acc + tl.dot(p16, a)
    else:
        gi = offs[:, None] * NGV + (c // GV)[None, :]
        return acc + tl.dot(p16, a * tl.load(vsp + gi, mask=tm[:, None], other=0.0)
                            + tl.load(vzp + gi, mask=tm[:, None], other=0.0))


@triton.jit
def _kivi_s(QKV, KC, VC, KS, KZ, VS, VZ, INVF, OP, MP, LP, ctx, chunk, qk_scale, sq_r, SPLITS, T,
            HKV: tl.constexpr, G: tl.constexpr, M: tl.constexpr, BM: tl.constexpr, D: tl.constexpr,
            BITS: tl.constexpr, BN: tl.constexpr, GK: tl.constexpr, GV: tl.constexpr,
            CONV: tl.constexpr, KFOLD: tl.constexpr, VFOLD: tl.constexpr):
    """SWAP variant of _kivi_h (split-j layout): scores kept transposed sT [BN, BM] (tokens = mma M side), one code
    load per plane j and per dot."""
    bh = tl.program_id(0)
    sp = tl.program_id(1)
    b = bh // HKV
    h = bh % HKV
    n = ctx + M
    PER: tl.constexpr = 8 // BITS
    W: tl.constexpr = D // PER
    NGV: tl.constexpr = D // GV
    KROW: tl.constexpr = BN <= GK
    rows = tl.arange(0, BM)
    rm = rows // G
    rg = rows % G
    rvalid = rows < G * M
    qrow = QKV + (b * M + rm)[:, None] * sq_r + (h * G + rg)[:, None] * D
    lim = ctx + rm
    start = sp * chunk
    end = tl.minimum(start + chunk, n)
    ww = tl.arange(0, W)
    kc0 = KC + bh.to(tl.int64) * T * W
    vc0 = VC + bh.to(tl.int64) * T * W
    ks0 = KS + bh.to(tl.int64) * (T // GK) * D
    kz0 = KZ + bh.to(tl.int64) * (T // GK) * D
    vs0 = VS + bh.to(tl.int64) * T * NGV
    vz0 = VZ + bh.to(tl.int64) * T * NGV
    m_i = tl.full([BM], float("-inf"), dtype=tl.float32)
    l_i = tl.zeros([BM], dtype=tl.float32)
    c0 = ww * PER
    c1 = ww * PER + 1
    c2 = ww * PER + 2
    c3 = ww * PER + 3
    q0 = _rope_q(qrow, INVF, ctx, rm, rvalid, c0, D) * qk_scale
    q1 = _rope_q(qrow, INVF, ctx, rm, rvalid, c1, D) * qk_scale
    if PER == 4:
        q2 = _rope_q(qrow, INVF, ctx, rm, rvalid, c2, D) * qk_scale
        q3 = _rope_q(qrow, INVF, ctx, rm, rvalid, c3, D) * qk_scale
    else:
        q2 = q0
        q3 = q0
    a0 = tl.zeros([BM, W], dtype=tl.float32)
    a1 = tl.zeros([BM, W], dtype=tl.float32)
    a2 = tl.zeros([BM, W], dtype=tl.float32)
    a3 = tl.zeros([BM, W], dtype=tl.float32)
    zacc = tl.zeros([BM], dtype=tl.float32)
    for t0 in range(start, end, BN):
        offs = t0 + tl.arange(0, BN)
        tm = offs < end
        if KROW:
            ksp = ks0 + (t0 // GK) * D
            kzp = kz0 + (t0 // GK) * D
        else:
            ksp = ks0
            kzp = kz0
        sT = tl.zeros([BN, BM], dtype=tl.float32)
        sT = _s_plane(sT, q0, kc0, ksp, kzp, offs, tm, ww, c0, 0, W, BITS, CONV, KFOLD, KROW, GK, D)
        sT = _s_plane(sT, q1, kc0, ksp, kzp, offs, tm, ww, c1, 1, W, BITS, CONV, KFOLD, KROW, GK, D)
        if PER == 4:
            sT = _s_plane(sT, q2, kc0, ksp, kzp, offs, tm, ww, c2, 2, W, BITS, CONV, KFOLD, KROW, GK, D)
            sT = _s_plane(sT, q3, kc0, ksp, kzp, offs, tm, ww, c3, 3, W, BITS, CONV, KFOLD, KROW, GK, D)
        sT = tl.where((offs[:, None] <= lim[None, :]) & tm[:, None], sT, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(sT, 0))
        m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
        alpha = tl.exp2(m_i - m_safe)
        pT = tl.exp2(sT - m_safe[None, :])
        l_i = l_i * alpha + tl.sum(pT, 0)
        if VFOLD:
            vsc = tl.load(vs0 + offs, mask=tm, other=0.0).to(tl.float32)
            vzr = tl.load(vz0 + offs, mask=tm, other=0.0).to(tl.float32)
            zacc = zacc * alpha + tl.sum(pT * vzr[:, None], 0)
            p16 = tl.trans((pT * vsc[:, None]).to(tl.float16))
        else:
            p16 = tl.trans(pT.to(tl.float16))
        a0 = _o_plane(a0 * alpha[:, None], p16, vc0, vs0, vz0, offs, tm, ww, c0, 0, W, BITS, CONV, VFOLD, GV, NGV)
        a1 = _o_plane(a1 * alpha[:, None], p16, vc0, vs0, vz0, offs, tm, ww, c1, 1, W, BITS, CONV, VFOLD, GV, NGV)
        if PER == 4:
            a2 = _o_plane(a2 * alpha[:, None], p16, vc0, vs0, vz0, offs, tm, ww, c2, 2, W, BITS, CONV, VFOLD, GV, NGV)
            a3 = _o_plane(a3 * alpha[:, None], p16, vc0, vs0, vz0, offs, tm, ww, c3, 3, W, BITS, CONV, VFOLD, GV, NGV)
        m_i = m_new
    o = (bh * SPLITS + sp) * BM + rows
    tl.store(OP + o[:, None] * D + c0[None, :], a0 + zacc[:, None])
    tl.store(OP + o[:, None] * D + c1[None, :], a1 + zacc[:, None])
    if PER == 4:
        tl.store(OP + o[:, None] * D + c2[None, :], a2 + zacc[:, None])
        tl.store(OP + o[:, None] * D + c3[None, :], a3 + zacc[:, None])
    tl.store(MP + o, m_i)
    tl.store(LP + o, l_i)


def plan_ok(cfg, gk, gv, D=128):
    if cfg.get("cuda") == 6:
        return cfg["BN"] == 32 * cfg["num_warps"] and gk == gv and gk in (32, 128)
    if cfg.get("cuda") in (2, 3, 4, 5):
        return cfg["BN"] == 16 * cfg["num_warps"] and gk == gv and gk in (32, 128)
    if cfg.get("cuda"):
        return cfg["BN"] == 16 and gk == gv and gk in (32, 128)
    if cfg["kfold"] and cfg["BN"] > gk:
        return False
    if cfg["vfold"] and gv != D:
        return False
    if cfg.get("swap"):
        if not cfg["splitj"]:
            return False
        if cfg["vfold"] and cfg.get("num_stages", 1) > 1 and triton.__version__.startswith("3.0"):
            return False  # same Triton 3.0.0 abort as below
    if cfg["splitj"] and cfg["vfold"] and cfg.get("num_stages", 1) > 1 and triton.__version__.startswith("3.0"):
        return False  # Triton 3.0.0: "LLVM ERROR: mma16816 data type not supported" (process abort), 11-29
    return True


def kivi_h_partials(qkv, c, layer, ctx, M, G, inv_freq, ws, splits, chunk, cfg):
    """cfg: dict(BN, splitj, conv, kfold, vfold, num_warps, num_stages[, swap]); chunk a multiple of BN."""
    assert chunk % cfg["BN"] == 0 and plan_ok(cfg, c.gk, c.gv, c.D)
    OP, MP, LP, BM = ws
    if cfg.get("cuda") == 6:
        import kivi_cuda
        kivi_cuda.partials_v6(qkv, c, layer, ctx, ws, splits, chunk, cfg["num_warps"], cfg["num_stages"], cfg["mb"],
                              c.D ** -0.5 * K.LOG2E)
        return splits
    if cfg.get("cuda") == 5:
        import kivi_cuda
        kivi_cuda.partials_v5(qkv, c, layer, ctx, ws, splits, chunk, cfg["num_warps"], cfg["num_stages"], cfg["mb"],
                              c.D ** -0.5 * K.LOG2E)
        return splits
    if cfg.get("cuda") == 4:
        import kivi_cuda
        kivi_cuda.partials_v4(qkv, c, layer, ctx, ws, splits, chunk, cfg["num_warps"], cfg["num_stages"], cfg["mb"],
                              c.D ** -0.5 * K.LOG2E)
        return splits
    if cfg.get("cuda") == 3:
        import kivi_cuda
        kivi_cuda.partials_v3(qkv, c, layer, ctx, ws, splits, chunk, cfg["num_warps"], cfg["num_stages"], cfg["mb"],
                              c.D ** -0.5 * K.LOG2E)
        return splits
    if cfg.get("cuda") == 2:  # csrc/kivi_mma.cu v2: cp.async ring, warps merged per CTA (BN = 16 num_warps)
        import kivi_cuda
        kivi_cuda.partials_v2(qkv, c, layer, ctx, ws, splits, chunk, cfg["num_warps"], cfg["num_stages"],
                              c.D ** -0.5 * K.LOG2E)
        return splits
    if cfg.get("cuda"):  # csrc/kivi_mma.cu: one warp per split, `splits` partials of `chunk` tokens (BN = 16 steps)
        import kivi_cuda
        kivi_cuda.partials(qkv, c, layer, ctx, ws, splits, chunk, cfg["num_warps"], c.D ** -0.5 * K.LOG2E)
        return splits
    if cfg.get("swap"):
        _kivi_s[(c.B * c.Hkv, splits)](qkv, c.kc[layer], c.vc[layer], c.ks[layer], c.kz[layer], c.vs[layer], c.vz[layer],
                                       inv_freq, OP, MP, LP, ctx, chunk, c.D ** -0.5 * K.LOG2E, qkv.stride(0), splits, c.T,
                                       HKV=c.Hkv, G=G, M=M, BM=BM, D=c.D, BITS=c.bits, BN=cfg["BN"], GK=c.gk, GV=c.gv,
                                       CONV=cfg["conv"], KFOLD=cfg["kfold"], VFOLD=cfg["vfold"],
                                       num_warps=cfg["num_warps"], num_stages=cfg["num_stages"])
        return splits
    _kivi_h[(c.B * c.Hkv, splits)](qkv, c.kc[layer], c.vc[layer], c.ks[layer], c.kz[layer], c.vs[layer], c.vz[layer],
                                   inv_freq, OP, MP, LP, ctx, chunk, c.D ** -0.5 * K.LOG2E, qkv.stride(0), splits, c.T,
                                   HKV=c.Hkv, G=G, M=M, BM=BM, D=c.D, BITS=c.bits, BN=cfg["BN"], GK=c.gk, GV=c.gv,
                                   SPLITJ=cfg["splitj"], CONV=cfg["conv"], KFOLD=cfg["kfold"], VFOLD=cfg["vfold"],
                                   num_warps=cfg["num_warps"], num_stages=cfg["num_stages"])
    return splits


def combine(ws, splits, out, B, Hkv, G, M, D=128):
    OP, MP, LP, BM = ws
    K._attn_combine[(B * Hkv, G * M)](OP, MP, LP, out, splits, HKV=Hkv, G=G, M=M, BM=BM, D=D,
                                      SP2=min(32, max(2, triton.next_power_of_2(splits))), num_warps=4)
    return out


# ------------------------------------------------------------------------------------------------- quantizers / check
def pack(q, bits):
    per = 8 // bits
    q = q.unflatten(-1, (-1, per))
    out = q[..., 0].clone()
    for j in range(1, per):
        out |= q[..., j] << (bits * j)
    return out


def quant_cache(c, kvf, layer=0):
    """Fill layer of c from fp32 kvf [2, B, H, T, D] with KIVI asymmetric min-max quantization."""
    L = 2 ** c.bits - 1
    k = kvf[0].float().unflatten(2, (-1, c.gk))  # [B, H, T/gk, gk, D]
    lo, hi = k.amin(3), k.amax(3)
    s = ((hi - lo) / L).clamp(min=1e-6)
    q = torch.round((k - lo[:, :, :, None]) / s[:, :, :, None]).clamp(0, L).to(torch.uint8).flatten(2, 3)
    c.kc[layer].copy_(pack(q, c.bits)); c.ks[layer].copy_(s.half()); c.kz[layer].copy_(lo.half())  # noqa: E702
    v = kvf[1].float().unflatten(-1, (-1, c.gv))  # [B, H, T, D/gv, gv]
    lo, hi = v.amin(-1), v.amax(-1)
    s = ((hi - lo) / L).clamp(min=1e-6)
    q = torch.round((v - lo[..., None]) / s[..., None]).clamp(0, L).to(torch.uint8).flatten(-2)
    c.vc[layer].copy_(pack(q, c.bits)); c.vs[layer].copy_(s.half()); c.vz[layer].copy_(lo.half())  # noqa: E702


def dequant(c, layer=0):
    """fp32 K, V [B, H, T, D] from the stored codes and fp16 scales (reference)."""
    L = 2 ** c.bits - 1
    per = 8 // c.bits

    def up(x):
        return torch.stack([(x >> (c.bits * j)) & L for j in range(per)], -1).flatten(-2).float()
    Kd = up(c.kc[layer]) * c.ks[layer].float().repeat_interleave(c.gk, 2) + c.kz[layer].float().repeat_interleave(c.gk, 2)
    Vd = (up(c.vc[layer]).unflatten(-1, (-1, c.gv)) * c.vs[layer].float()[..., None]
          + c.vz[layer].float()[..., None]).flatten(-2)
    return Kd, Vd


@torch.no_grad()
def check(cfg, bits=2, gk=32, gv=32, B=2, ctx=1000, M=1, G=4, Hkv=8, D=128, splits=None, seed=0):
    """max |kernel - fp32 reference| / max |reference|, and bitwise determinism over two runs."""
    torch.manual_seed(seed)
    inv = K.inv_freq_llama(D)
    T = -(-(ctx + M + 8) // max(gk, cfg["BN"])) * max(gk, cfg["BN"])
    kvf = torch.randn(2, B, Hkv, T, D, device="cuda")
    kvf[0] += torch.randn(1, Hkv, 1, D, device="cuda") * 3  # per-channel K outliers, as in real keys
    c = KIVICacheG(1, B, Hkv, T, bits, gk, gv, D)
    quant_cache(c, kvf)
    Kd, Vd = dequant(c)
    qkv = torch.randn(B * M, (Hkv * G + 2 * Hkv) * D, device="cuda").to(torch.bfloat16)
    if splits is None:
        splits, chunk = K.split_plan(B, Hkv, ctx + M, cfg["BN"], 256)
    else:
        chunk = -(-(-(-(ctx + M) // splits)) // cfg["BN"]) * cfg["BN"]
        splits = -(-(ctx + M) // chunk)
    ws = K.attn_workspace(B, Hkv, G, M, splits)
    outs = []
    for _ in range(2):
        out = torch.empty(B * M, Hkv * G * D, device="cuda", dtype=torch.float32)  # fp32: kernel error only
        kivi_h_partials(qkv, c, 0, ctx, M, G, inv, ws, splits, chunk, cfg)
        combine(ws, splits, out, B, Hkv, G, M, D)
        outs.append(out)
    ref = K.ref_attention(qkv, Kd, Vd, ctx, M, Hkv, G, inv).float()
    err = (outs[0].float() - ref).abs().max().item()
    return dict(max_abs_err=err, ref_max=ref.abs().max().item(), rel=err / ref.abs().max().item(),
                deterministic=bool(torch.equal(outs[0], outs[1])), splits=splits, chunk=chunk)
