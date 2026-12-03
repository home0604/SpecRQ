"""Residual / additive VQ codec of KV head vectors (fake-quant reference, torch only).

A KV head vector x [D = 128] (pre- or post-RoPE K, plain V) is standardised per channel (specrq.vq.norm), permuted to the
codebook layout (specrq.vq.layout), split into D / d sub-vectors of length d and encoded stage by stage:
greedy residual nearest codeword in exact fp32 (argmin of |c|^2 - 2 r.c; ties -> the lowest index, torch argmin).
Codebook granularity:
  per_pos False: one codebook per (layer, side, kv-head, stage) shared over the D / d positions, cb [H, C_s, d];
  per_pos True : one codebook per (kv-head, position), cb [H * D / d, C_s, d] with row index h * D / d + p
                 (position-group files expand their [H, g, K, d] groups with pg_expand).
A k-stage prefix reads the first k codes: recon_k = sum_{s<k} cb_s[code_s] (decoded with the same or, e.g. for the
e4m3 kernel emulation, other tables of the same shapes).

Moved from experiments/25_kvtau/kvtau_common.py (encode_stages, gather_cb, the body of KVQuant.quant) and
experiments/50_vq_cbspace/export_cb.py (pg_expand), restructure step 2a; the old names are re-exported there.
"""
from __future__ import annotations

import torch

from .layout import from_layout, to_layout
from .norm import destandardize, standardize


@torch.no_grad()
def encode_stages(r, cbs, chunk=1 << 16):
    """r [H, N, d] fp32 residual (modified copy), cbs list of [H, C_s, d] fp32 -> codes list of [H, N] long."""
    r = r.clone()
    codes = []
    for cb in cbs:
        cn = (cb * cb).sum(-1)  # [H, C]
        cs = torch.empty(r.shape[:2], dtype=torch.long, device=r.device)
        for i in range(0, r.shape[1], chunk):
            rr = r[:, i:i + chunk]
            dist = cn[:, None, :] - 2 * torch.bmm(rr, cb.transpose(1, 2))
            c = dist.argmin(-1)
            cs[:, i:i + chunk] = c
            r[:, i:i + chunk] = rr - torch.gather(cb, 1, c[..., None].expand(-1, -1, cb.shape[-1]))
        codes.append(cs)
    return codes


def gather_cb(cb, c):
    """cb [H, C, d], codes c [H, N] -> codewords [H, N, d]"""
    return torch.gather(cb, 1, c[..., None].expand(-1, -1, cb.shape[-1]))


def pg_expand(c, d, D=128):
    """[H, g, K, d] group codebook -> [H * D / d, K, d] per-position codebook (group j repeated for its positions)."""
    H, g, K, _ = c.shape
    P = D // d
    return c.repeat_interleave(P // g, dim=1).reshape(H * P, K, d)


def to_subvec(x, d, layout, per_pos=False, mu=None, sd=None):
    """x [B, T, H, D] (any float dtype) -> fp32 sub-vectors [H, B * T * D / d, d] (per_pos False, row order (token, pos))
    or [H * D / d, B * T, d] (per_pos True), after the channel standardisation (if mu is not None) and the layout."""
    B, T, H, D = x.shape
    xf = x.float()
    if mu is not None:
        xf = standardize(xf, mu, sd)
    xl = to_layout(xf, layout).reshape(B * T, H, D // d, d)
    if per_pos:
        return xl.permute(1, 2, 0, 3).reshape(H * (D // d), B * T, d)
    return xl.permute(1, 0, 2, 3).reshape(H, -1, d)


def from_subvec(acc, shape, d, layout, per_pos=False, mu=None, sd=None):
    """inverse of to_subvec: sub-vectors -> [B, T, H, D] fp32 in HF order, de-standardised (if mu is not None)."""
    B, T, H, D = shape
    if per_pos:
        y = acc.reshape(H, D // d, B * T, d).permute(2, 0, 1, 3).reshape(B, T, H, D)
    else:
        y = acc.reshape(H, B * T, D // d, d).permute(1, 0, 2, 3).reshape(B, T, H, D)
    y = from_layout(y, layout)
    if mu is not None:
        y = destandardize(y, mu, sd)
    return y


def decode_stages(cbs, codes, like):
    """sum_s gather_cb(cbs[s], codes[s]) accumulated from zeros_like(like) in stage order (as quant_levels)."""
    acc = torch.zeros_like(like)
    for cb, c in zip(cbs, codes):
        acc = acc + gather_cb(cb, c)
    return acc


@torch.no_grad()
def quant_levels(x, cbs, d, layout, levels, mu=None, sd=None, per_pos=False, decode_cbs=None):
    """fake-quant x [B, T, H, D] (any float dtype) -> {level: recon, same shape / dtype} for every level in `levels`
    (level k = first k stages). cbs: list over stages of fp32 codebooks (encode; at least max(levels) of them);
    decode_cbs: tables used for the reconstruction (default cbs). mu / sd: channel tables or None (no standardisation)."""
    xl = to_subvec(x, d, layout, per_pos, mu, sd)
    nmax = max(levels)
    codes = encode_stages(xl, cbs[:nmax])
    dec = cbs if decode_cbs is None else decode_cbs
    out, acc = {}, torch.zeros_like(xl)
    for s in range(nmax):
        acc = acc + gather_cb(dec[s], codes[s])
        if s + 1 in levels:
            y = from_subvec(acc, x.shape, d, layout, per_pos, mu, sd)
            out[s + 1] = y.to(x.dtype)
    return out
