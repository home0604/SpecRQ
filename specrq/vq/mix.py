"""Per-layer codebook mixes of two 'p'-format files (layer l from B if l is in layers_b, else from A).

Plain mix: both files have one stage, same layout. pad_stages: A may have fewer stages than B (and a different d); the
layers taken from the file with fewer stages get all-zero codebooks (the layer's own d) for the missing stages, so at
level = len(B sizes) they reconstruct bit-identically to their own level. Either file may itself be a mix (d_layer).
Moved from experiments/50_vq_cbspace/mix_cb.py (restructure step 2a); mix_cb.py keeps the CLI and the proxy ranking.
"""
from __future__ import annotations

import torch

from .format import layer_bits, layer_d, stage_bits


def check_mixable(A, B, pad_stages):
    """the asserts of mix_cb.py"""
    NL = len(A["cb"])
    if pad_stages:
        assert len(B["cb"]) == NL and A["layout"] == B["layout"] and len(A["sizes"]) <= len(B["sizes"])
        assert list(B["sizes"][:len(A["sizes"])]) == list(A["sizes"]) or len(A["sizes"]) == 1
        assert not A.get("per_pos") and not B.get("per_pos")
    else:
        assert len(B["cb"]) == NL and A["layout"] == B["layout"] and len(A["sizes"]) == len(B["sizes"]) == 1, "1-stage files only"


def parse_layers(spec):
    """'2-17' / '0,3,5' / '0-3,9' -> sorted list of layer indices"""
    lb = set()
    for part in spec.split(","):
        x, _, y = part.partition("-")
        lb |= set(range(int(x), int(y or x) + 1))
    return sorted(lb)


def mean_bits(A, B, layers_b, pad_stages):
    """mean over layers of the bits / element (pad_stages: per layer from its non-zero stages)"""
    NL = len(A["cb"])
    if pad_stages:
        return sum(layer_bits(B if l in layers_b else A, l) for l in range(NL)) / NL
    bits_a, bits_b = stage_bits(A["sizes"], A["d"]), stage_bits(B["sizes"], B["d"])
    return sum(bits_b if l in layers_b else bits_a for l in range(NL)) / NL


def padded_stages(A, B, layers_b, l):
    """layer l's stage lists [K, V]; zero-padded to B's stage count"""
    src = (B if l in layers_b else A)["cb"][l]
    out = []
    for kv in range(2):
        st_l = list(src[kv])
        for s_ in range(len(st_l), len(B["sizes"])):
            z = B["cb"][l][kv][s_]
            st_l.append(torch.zeros(z.shape[0], z.shape[1], st_l[0].shape[-1], dtype=z.dtype))  # the layer's own d
        out.append(st_l)
    return out


def mix(A, B, layers_b, pad_stages, trained):
    """the mixed 'p'-format dict (B's keys and key order; d_layer per layer; trained = provenance dict)"""
    NL = len(A["cb"])
    pick = lambda l: B if l in layers_b else A  # noqa: E731
    st = {k: v for k, v in B.items() if k not in ("cb", "mu", "sd", "trained")}
    st.update(d=B["d"], d_layer=[layer_d(pick(l), l) for l in range(NL)], sizes=list(B["sizes"]),
              cb=[padded_stages(A, B, layers_b, l) if pad_stages else pick(l)["cb"][l] for l in range(NL)],
              mu=[pick(l)["mu"][l] for l in range(NL)], sd=[pick(l)["sd"][l] for l in range(NL)], trained=trained)
    return st
