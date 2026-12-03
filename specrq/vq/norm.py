"""Normalisation of KV vectors before the codebook: static per-channel standardisation and per-block statistics.

- standardize / destandardize: (x - mu) / sd and y * sd + mu with the per-(layer, side) channel tables mu / sd [Hkv, D]
  of a 'p'-format file (KVQuant's chnorm path; block-mean formats store mu = 0 and the sd of x - block mean).
- block_means / block_sds: per-position mean (sd) of its block of N positions, blocks [kN, (k+1)N) in absolute positions,
  positions < skip (exact attention sinks) left out of the statistics.
Moved from experiments/44_vq_pos/bmu_tau.py (block_means, block_sds; bmu_tau re-exports them) and
experiments/25_kvtau/kvtau_common.py KVQuant.quant (the standardisation expressions), restructure step 2a.
"""
from __future__ import annotations

import torch


def standardize(x, mu, sd):
    """(x - mu) / sd (fp32 x, channel tables broadcast over the leading dims)"""
    return (x - mu) / sd


def destandardize(y, mu, sd):
    """inverse of standardize: y * sd + mu"""
    return y * sd + mu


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
