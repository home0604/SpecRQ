"""E7: draft-step non-GEMM overhead - fp16 INT4 draft activations (--draft_fp16) and Triton elementwise fusion (--fuse).

Hooked from e2e_real.main (only when one of the two flags is given; with both off nothing here is imported and the
original code path runs unchanged).

--draft_fp16 (needs --draft_w4): the INT4 (Marlin) draft keeps its residual stream in fp16, so the Marlin linears take
  and return fp16 without the two per-call casts of e2e_w4.MLin (bf16 -> fp16 input, fp16 -> bf16 output). RMSNorm
  weights are fp16 copies. The attention contract is unchanged: the qkv Marlin output is cast to bf16 once per layer
  (the input of append_kv / bf_partial / the VQ LUT kernel), and the draft Attn objects' combine output buffer is fp16
  (the Triton combine kernel stores its bf16-rounded result into the fp16 buffer: no extra kernel, values = the bf16
  result converted to fp16), which is the o-proj Marlin input. Embedding output is cast to fp16 once per step (or
  produced in fp16 by the fused embedding), the final hidden state goes to the bf16 lm_head (fused: the final RMSNorm
  writes bf16; unfused: one cast per step).
--fuse: AR, verify and draft forwards (all of them: the AR baseline gets the same optimization) use
  add_rms   : residual add (h += d, in place) + RMSNorm in one kernel, output dtype selectable (fp16 for the INT4
              draft's Marlin input); same rounding structure as e2e_real.rms (fp32 stats, (x * r) rounded to x.dtype,
              * w rounded to the output dtype)
  silu_mul  : SiLU(gate) * up on the packed gate|up GEMM output (silu rounded to the input dtype first, as torch)
  embed     : vocab-parallel embedding lookup with the out-of-shard mask in one kernel (output dtype selectable)
  argmax_key: per-row max / first argmax over the bf16 logit shard -> the int64 (value, -index) key of
              e2e_real.gargmax (fp32 max, ties -> smallest index) in one kernel
  The INT4 draft without --draft_fp16 keeps e2e_w4.MLin (bf16 residual, casts around Marlin) and only fuses the
  elementwise ops. Prefill is not changed (it calls e2e_real.layer_post / rms directly), so the target KV cache after
  prefill is identical with and without the flags.
RoPE: already fused into append_kv / bf_partial / the LUT kernel (e2e_kern), nothing to do. torch.compile is not used
(CUDA-graph capture of the whole draft / verify loop + the Marlin / LUT custom ops; plain Triton launches are
graph-capturable as the existing e2e_kern kernels show).
"""
from __future__ import annotations

import sys

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from triton.language.extra import libdevice

IMAX = 2 ** 31 - 1


# ------------------------------------------------------------------------------------------------------------ kernels
@triton.jit
def _add_rms(X, R, W, Y, eps, N: tl.constexpr, HAS_RES: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    off = tl.arange(0, BLOCK)
    msk = off < N
    x = tl.load(X + row * N + off, mask=msk, other=0.0)
    if HAS_RES:
        d = tl.load(R + row * N + off, mask=msk, other=0.0)
        x = (x.to(tl.float32) + d.to(tl.float32)).to(X.dtype.element_ty)
        tl.store(X + row * N + off, x, mask=msk)
    xf = x.to(tl.float32)
    var = tl.sum(xf * xf, 0) / N
    r = libdevice.rsqrt(var + eps)
    t = (xf * r).to(X.dtype.element_ty).to(tl.float32)
    w = tl.load(W + off, mask=msk, other=0.0).to(tl.float32)
    tl.store(Y + row * N + off, (t * w).to(Y.dtype.element_ty), mask=msk)


@triton.jit
def _silu_mul(GU, O, I: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    c = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    m = c < I
    g = tl.load(GU + row * (2 * I) + c, mask=m, other=0.0)
    u = tl.load(GU + row * (2 * I) + I + c, mask=m, other=0.0).to(tl.float32)
    gf = g.to(tl.float32)
    s = libdevice.div_rn(gf, 1.0 + libdevice.exp(-gf)).to(g.dtype).to(tl.float32)
    tl.store(O + row * I + c, (s * u).to(O.dtype.element_ty), mask=m)


@triton.jit
def _embed(TOK, tstride, E, O, lo, vs, D: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    t = tl.load(TOK + row * tstride).to(tl.int64) - lo  # tokens may be a strided view (draft: dtok[:, j])
    ok = (t >= 0) & (t < vs)
    tc = tl.minimum(tl.maximum(t, 0), vs - 1)  # = torch clamp(0, vs - 1): same row -> same signed zeros
    off = tl.arange(0, BLOCK)
    msk = off < D
    e = tl.load(E + tc * D + off, mask=msk, other=0.0).to(tl.float32)
    e = e * ok.to(tl.float32)  # = torch: e * ok (0 / 1), keeps -0.0 for out-of-shard rows like the original
    tl.store(O + row * D + off, e.to(O.dtype.element_ty), mask=msk)


@triton.jit
def _argmax_key(LG, KEY, V, stride, off, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    lane = tl.arange(0, BLOCK)
    bv = tl.full([BLOCK], float("-inf"), tl.float32)
    bi = tl.zeros([BLOCK], dtype=tl.int32)
    for c0 in range(0, V, BLOCK):
        c = c0 + lane
        x = tl.load(LG + row * stride + c, mask=c < V, other=float("-inf")).to(tl.float32)
        up = x > bv  # strict: each lane keeps its first maximum
        bv = tl.where(up, x, bv)
        bi = tl.where(up, c, bi)
    mx = tl.max(bv, 0)
    ix = tl.min(tl.where(bv == mx, bi, 2147483647), 0)
    b = mx.to(tl.int32, bitcast=True)
    k32 = tl.where(b >= 0, b, b ^ 0x7FFFFFFF).to(tl.int64)
    key = (k32 << 32) | (2147483647 - (ix + off)).to(tl.int64)
    tl.store(KEY + row, key)


# ----------------------------------------------------------------------------------------------------------- wrappers
EPS = 1e-5


def add_rms(h, d, w, out_dtype=None):
    """d is None: y = rms(h) * w. Else: h += d (in place, rounded to h.dtype), y = rms(h) * w. -> y [rows, N]."""
    assert h.is_contiguous() and h.dim() == 2 and (d is None or (d.is_contiguous() and d.shape == h.shape))
    rows, N = h.shape
    y = torch.empty(rows, N, dtype=out_dtype or h.dtype, device=h.device)
    _add_rms[(rows,)](h, d if d is not None else h, w, y, EPS, N=N, HAS_RES=d is not None,
                      BLOCK=triton.next_power_of_2(N), num_warps=8)
    return y


def silu_mul(gu, inter, out_dtype=None):
    assert gu.is_contiguous() and gu.shape[1] == 2 * inter
    rows = gu.shape[0]
    o = torch.empty(rows, inter, dtype=out_dtype or gu.dtype, device=gu.device)
    BL = 1024
    _silu_mul[(rows, triton.cdiv(inter, BL))](gu, o, I=inter, BLOCK=BL, num_warps=4)
    return o


def embed_lookup(table, tokens, lo, out_dtype):
    """tokens: 1-D, any stride (the draft passes the column view dtok[:, j], stride gamma + 1)."""
    assert tokens.dim() == 1 and table.is_contiguous()
    rows = tokens.shape[0]
    vs, Dm = table.shape
    o = torch.empty(rows, Dm, dtype=out_dtype, device=table.device)
    _embed[(rows,)](tokens, tokens.stride(0), table, o, lo, vs, D=Dm, BLOCK=triton.next_power_of_2(Dm), num_warps=4)
    return o


def argmax_key(lg, off):
    assert lg.stride(1) == 1
    rows, V = lg.shape
    key = torch.empty(rows, dtype=torch.int64, device=lg.device)
    _argmax_key[(rows,)](lg, key, V, lg.stride(0), off, BLOCK=2048, num_warps=8)
    return key


# --------------------------------------------------------------------------------------------- reference (unfused) ops
def ref_rms(x, w, out_dtype=None):
    """out_dtype None: = e2e_real.rms. Else the torch semantics of the fused kernel's output conversion:
    (x * r) rounded to x.dtype, times w in fp32 (type promotion), rounded once to out_dtype."""
    xf = x.float()
    t = (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + EPS)).to(x.dtype)
    return t * w if out_dtype is None else (t.float() * w.float()).to(out_dtype)


def ref_key(lg, off):  # = the per-rank part of e2e_real.gargmax
    mx, ix = lg.float().max(-1)
    b = mx.view(torch.int32)
    key32 = torch.where(b >= 0, b, b ^ 0x7FFFFFFF).to(torch.int64)
    return (key32 << 32) | (IMAX - (ix + off)).to(torch.int64)


def _err(a, b):
    a, b = a.float(), b.float()
    d = (a - b).abs()
    return {"max_abs": d.max().item(), "max_rel": (d / b.abs().clamp_min(1e-6)).max().item(),
            "frac_neq": (a != b).float().mean().item(), "ref_absmax": b.abs().max().item()}


def selftest(seed=0, verbose=False):
    """each fused kernel vs the original torch ops on random data; asserts on failure; returns the error table."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    rn = lambda *s, sc=1.0: torch.randn(*s, generator=g, device="cuda") * sc  # noqa: E731
    res = {}
    for dt, odt in ((torch.bfloat16, None), (torch.float16, None), (torch.float16, torch.bfloat16),
                    (torch.bfloat16, torch.float16)):
        for rows in (1, 15, 105):
            h = rn(rows, 4096, sc=3.0).to(dt)
            h[:, 7] *= 100  # a massive-activation channel
            d = rn(rows, 4096).to(dt)
            w = (1 + 0.1 * rn(4096)).to(dt)
            href = h + d
            yref = ref_rms(href, w, odt)
            h2 = h.clone()
            y = add_rms(h2, d, w, odt)
            assert torch.equal(h2, href), "add_rms residual add is not exact"
            e = _err(y, yref)
            y0 = add_rms(h.clone(), None, w, odt)
            e0 = _err(y0, ref_rms(h, w, odt))
            key = f"add_rms {str(dt)[6:]}->{str(odt or dt)[6:]} rows{rows}"
            res[key] = e
            res[key + " nores"] = e0
            # tolerance: fp32 reduction-order differences flip a rounding of (x * r) in rare elements (1 ulp of the
            # output dtype, x2 for the w product)
            ulp = 2 ** -7 if (odt or dt) == torch.bfloat16 else 2 ** -10
            for ee in (e, e0):
                assert ee["max_rel"] <= 2.5 * ulp and ee["frac_neq"] < 1e-3, (key, ee)
    for dt in (torch.bfloat16, torch.float16):
        for inter in (3584, 14336):
            gu = rn(15, 2 * inter, sc=3.0).to(dt)
            ref = F.silu(gu[:, :inter]) * gu[:, inter:]
            o = silu_mul(gu, inter)
            e = _err(o, ref)
            res[f"silu_mul {str(dt)[6:]} I{inter}"] = e
            ulp = 2 ** -7 if dt == torch.bfloat16 else 2 ** -10
            assert e["max_rel"] <= 2.5 * ulp and e["frac_neq"] < 1e-3, ("silu_mul", dt, e)
    for vs, lo in ((2048, 2048), (2048, 0), (8192, 0)):  # small tables (kernel does not depend on the shard size)
        tab = rn(vs, 4096, sc=0.02).to(torch.bfloat16)
        tok = torch.randint(0, 8192, (105,), generator=g, device="cuda")
        loc = tok - lo
        ok = (loc >= 0) & (loc < vs)
        ref = F.embedding(loc.clamp(0, vs - 1), tab) * ok[:, None].to(torch.bfloat16)
        o = embed_lookup(tab, tok, lo, torch.bfloat16)
        assert torch.equal(o, ref) and torch.equal(o.view(torch.int16), ref.view(torch.int16)), "embed bf16 not exact"
        o16 = embed_lookup(tab, tok, lo, torch.float16)
        assert torch.equal(o16, ref.to(torch.float16)), "embed fp16 != bf16 ref .to(fp16)"
        # strided 1-D token view, as the draft loop passes it (dtok[:, j] of a [15, gamma + 1] buffer)
        dt2 = torch.randint(0, 8192, (15, 7), generator=g, device="cuda")
        for j in (0, 3, 6):
            t = dt2[:, j]
            lt = t - lo
            okt = (lt >= 0) & (lt < vs)
            rt = F.embedding(lt.clamp(0, vs - 1), tab) * okt[:, None].to(torch.bfloat16)
            assert torch.equal(embed_lookup(tab, t, lo, torch.bfloat16), rt), ("embed strided tokens", vs, lo, j)
        res[f"embed vs{vs}"] = {"exact": True, "strided_tokens": True}
    for V in (32064, 128256):
        for rows in (1, 15, 105):
            lg = rn(rows, V, sc=4.0).to(torch.bfloat16)
            lg[0, 100] = lg[0, 5000] = lg[0, V - 1] = 1e4  # exact ties -> smallest index
            if rows > 1:
                lg[1] = -1e4  # all negative row
                lg[1, 77] = lg[1, 3] = -1.0
            k = argmax_key(lg, 12345)
            assert torch.equal(k, ref_key(lg, 12345)), ("argmax_key", V, rows)
            res[f"argmax_key V{V} rows{rows}"] = {"exact": True}
    if verbose:
        for k, v in res.items():
            print(f"  {k:40s} {v}")
    return res


def combine_fp16_check():
    """the draft's fp16 combine buffer gets exactly the bf16 combine result converted to fp16."""
    import e2e_kern as EK
    B, Hkv, G, M, spt = 4, 8, 4, 1, 8
    ws = EK.workspace(B, Hkv, G, M, spt)
    OP, MP, LP, BM = ws
    OP.normal_()
    MP.normal_()
    LP.uniform_(0.5, 2.0)
    o16 = torch.empty(B * M, Hkv * G * 128, dtype=torch.float16, device="cuda")
    o32 = torch.empty(B * M, Hkv * G * 128, dtype=torch.bfloat16, device="cuda")
    if hasattr(ws, "ns"):
        ws.ns = spt
    EK.combine(ws, spt, o32, B, Hkv, G, M)
    EK.combine(ws, spt, o16, B, Hkv, G, M)
    assert torch.equal(o16, o32.to(torch.float16)), "combine into fp16 buffer != bf16 result .to(fp16)"
    return {"exact": True}


# ---------------------------------------------------------------------------------------------------------- forwards
def _key_to_token(key):
    return IMAX - (key & 0xFFFFFFFF)


def make_fused_forward(E):
    """bf16 forward of e2e_real (AR / verify / bf16 draft) with the fused elementwise kernels."""

    def gargmax(m, y):
        key = argmax_key(y @ m.lm_head.t(), E.RANK * m.vs)
        E.allreduce_max(key)  # = dist.all_reduce MAX (skipped for world 1 only with e2e_real MV_AR1=skip)
        return _key_to_token(key)

    def forward(m, tokens, attn):
        Ls = m.layers
        h = E.allreduce(embed_lookup(m.embed, tokens, E.RANK * m.vs, torch.bfloat16))
        y = add_rms(h, None, Ls[0]["n1"])
        for l, L in enumerate(Ls):
            o = attn(y @ L["qkv"].t(), l)
            y = add_rms(h, E.allreduce(o @ L["o"].t()), L["n2"])
            d = E.allreduce(silu_mul(y @ L["gu"].t(), m.inter) @ L["down"].t())
            y = add_rms(h, d, Ls[l + 1]["n1"] if l + 1 < len(Ls) else m.norm)
        return gargmax(m, y)
    forward.gargmax = gargmax
    return forward


def make_w4_forward(E, m, w4, fp16, fuse):
    """INT4 (Marlin) draft forward variants (e2e_w4.make_forward = fp16 False, fuse False)."""
    import e2e_w4
    mar = e2e_w4._marlin()
    tile = e2e_w4.MARLIN_TILE  # (thread_k, thread_n); default (-1, -1) = Marlin auto
    f16, bf = torch.float16, torch.bfloat16
    n16 = [(L["n1"].to(f16).contiguous(), L["n2"].to(f16).contiguous()) for L in m.layers]
    NLm = len(m.layers)

    def mm(W, a):  # Marlin fp16 x INT4 without casts (a must be fp16 contiguous)
        c = torch.empty(a.shape[0], W.N, dtype=f16, device=a.device)
        mar.mul(a, W.B, c, W.s, W.ws, *tile, -1, 16)
        return c

    def att16(attn, qkv16, l):  # attention contract: bf16 qkv in; combine writes the fp16 buffer of this draft Attn
        if attn.out.dtype != f16:
            attn.out = torch.empty(attn.out.shape, dtype=f16, device=attn.out.device)
        return attn(qkv16.to(bf), l)

    if fp16 and fuse:
        gargmax = make_fused_forward(E).gargmax

        def forward(m, tokens, attn):
            h = E.allreduce(embed_lookup(m.embed, tokens, E.RANK * m.vs, f16))
            y = add_rms(h, None, n16[0][0])
            for l, W in enumerate(w4.layers):
                o = att16(attn, mm(W["qkv"], y), l)
                y = add_rms(h, E.allreduce(mm(W["o"], o)), n16[l][1])
                d = E.allreduce(mm(W["down"], silu_mul(mm(W["gu"], y), m.inter)))
                y = add_rms(h, d, n16[l + 1][0]) if l + 1 < NLm else add_rms(h, d, m.norm, bf)
            return gargmax(m, y)
    elif fp16:
        def forward(m, tokens, attn):
            h = E.embed(m, tokens).to(f16)
            for l, W in enumerate(w4.layers):
                o = att16(attn, mm(W["qkv"], E.rms(h, n16[l][0])), l)
                h = h + E.allreduce(mm(W["o"], o))
                gu = mm(W["gu"], E.rms(h, n16[l][1]))
                h = h + E.allreduce(mm(W["down"], F.silu(gu[:, :m.inter]) * gu[:, m.inter:]))
            return E.gargmax(m, h.to(bf))
    elif fuse:  # bf16 residual, e2e_w4.MLin casts kept; elementwise fused
        gargmax = make_fused_forward(E).gargmax

        def forward(m, tokens, attn):
            Ls = m.layers
            h = E.allreduce(embed_lookup(m.embed, tokens, E.RANK * m.vs, bf))
            y = add_rms(h, None, Ls[0]["n1"])
            for l, (L, W) in enumerate(zip(Ls, w4.layers)):
                o = attn(W["qkv"](y), l)
                y = add_rms(h, E.allreduce(W["o"](o)), L["n2"])
                d = E.allreduce(W["down"](silu_mul(W["gu"](y), m.inter)))
                y = add_rms(h, d, Ls[l + 1]["n1"] if l + 1 < NLm else m.norm)
            return gargmax(m, y)
    else:
        return e2e_w4.make_forward(E, w4)
    return forward


def install(E, m, a, w4):
    """called from e2e_real.main after the model / INT4 draft are loaded; returns the record for rec['fuse']."""
    if a.draft_fp16 and not a.draft_w4:
        raise SystemExit("--draft_fp16 needs --draft_w4")
    st = selftest()
    st["combine_fp16"] = combine_fp16_check()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    info = {"draft_fp16": bool(a.draft_fp16), "fuse": bool(a.fuse), "selftest_passed": True, "selftest": st,
            "fused_ops": ["add_rms", "silu_mul", "embed", "argmax_key"] if a.fuse else [],
            "draft_act": ("fp16 residual, Marlin fp16 in/out, qkv->bf16 1 cast/layer, combine -> fp16 buffer"
                          if a.draft_fp16 else ("bf16 (MLin casts)" if w4 is not None else "bf16"))}
    if a.fuse:
        E.forward = make_fused_forward(E)  # AR, verify and (bf16) draft: run_ar / run_spec read the module global
    if w4 is not None and (a.draft_fp16 or a.fuse):
        E.DRAFT_FWD = make_w4_forward(E, m, w4, a.draft_fp16, a.fuse)
    E.log(f"[fuse] installed: draft_fp16={a.draft_fp16} fuse={a.fuse}; selftest passed")
    return info


if __name__ == "__main__":
    sys.path.insert(0, __import__("os").path.dirname(__file__))
    selftest(verbose=True)
    print("combine fp16:", combine_fp16_check())
    print("selftest passed")
