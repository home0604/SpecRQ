"""Channel layout of a 128-wide KV head vector: HF k_proj row order <-> the codebook layout.

'hf'   = HF order (identity);
'meta' = RoPE pairs (i, i + 64) adjacent, i.e. the Meta / torchtune order (pre-RoPE codebooks of experiments/25_kvtau).
Moved from experiments/25_kvtau/kvtau_common.py (restructure step 2a); that module re-exports both functions.
"""
from __future__ import annotations


def to_layout(x, layout):
    """[..., 128] HF order -> layout order."""
    if layout == "hf":
        return x
    return x.unflatten(-1, (2, 64)).transpose(-1, -2).flatten(-2)


def from_layout(x, layout):
    if layout == "hf":
        return x
    return x.unflatten(-1, (64, 2)).transpose(-1, -2).flatten(-2)
