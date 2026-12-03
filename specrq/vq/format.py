"""KV codebook file format ('p' format of the kvtau / magicvq / cbspace experiments): a torch.save'd dict.

Keys (written by experiments/50_vq_cbspace/export_cb.py, experiments/26_magicvq/rqd_train.py / calib scripts, mixed by
experiments/50_vq_cbspace/mix_cb.py; read by experiments/25_kvtau/kvtau_common.KVQuant):
  d            sub-vector length (int)
  sizes        per-stage codebook sizes [C_1, ..., C_S]
  sizes_kv     optional (export_cb --combos): per-side sizes [[K side], [V side]]
  layout       'hf' or 'meta' (specrq.vq.layout)
  variant      encoder variant, e.g. 'greedy'
  wmode        weight mode of the calibration model, e.g. 'bf16'
  post_rope    True = K codes are post-RoPE
  draft_levels stage prefixes a draft may read
  per_pos      True = one codebook per (kv-head, position) (specrq.vq.codec)
  cb           cb[l][kv][stage] fp16 / fp32 tensor [H, C_s, d] (per_pos: [H * D / d, C_s, d]); kv 0 = K, 1 = V
  mu, sd       mu[l][kv], sd[l][kv] channel tables [Hkv, 128] (or None: no standardisation)
  trained      provenance dict (tag, kind, precision, head_shared, args, ...)
  d_layer      optional (mix_cb): sub-vector length per layer (absent = d for every layer)
Zero-padded stages (mix_cb --pad_stages): an all-zero codebook adds an exact 0 to the reconstruction; such stages carry
no bits (layer_bits).
Moved from experiments/50_vq_cbspace/{export_cb,mix_cb}.py and experiments/26_magicvq/mv_common.py (cb_bytes, the
bits formula), restructure step 2a.
"""
from __future__ import annotations

import math

import torch


def load(path, **kw):
    """torch.load of a codebook file (kw passed through, e.g. weights_only=False)"""
    return torch.load(path, **kw)


def layer_d(st, l):
    """layer l's sub-vector length in file st (its d_layer if it is a mix)"""
    return st["d_layer"][l] if st.get("d_layer") is not None else st["d"]


def stage_bits(sizes, d, k=None):
    """bits / element of the first k stages (all if k is None): sum_s log2 C_s / d"""
    return sum(math.log2(c) for c in sizes[:k]) / d


def layer_bits(st, l):
    """bits / element of layer l in file st: its non-zero stages (zero-padded stages carry no bits)"""
    return sum(math.log2(c.shape[1]) for c in st["cb"][l][0] if bool(c.abs().sum() > 0)) / layer_d(st, l)


def cb_bytes(cb, level):
    """bytes of the codebooks (fp16 / bf16) read by a draft step using `level` stages (all layers, K and V);
    cb = cb[l][kv][stage] (a stage may be a tuple of tensors, e.g. GSRQ gain / shape)"""
    n = 0
    for l in range(len(cb)):
        for kv in range(2):
            for st in cb[l][kv][:level]:
                n += sum(t.numel() for t in (st if isinstance(st, tuple) else (st,)))
    return 2 * n


def p_dict(d, sizes, cb, mu, sd, trained, *, draft_levels, per_pos, sizes_kv=None, layout="hf", variant="greedy",
           wmode="bf16", post_rope=True):
    """a 'p'-format dict in the key order of export_cb.py (sizes_kv, when given, right after sizes)"""
    st = {"d": d, "sizes": sizes}
    if sizes_kv is not None:
        st["sizes_kv"] = sizes_kv
    st.update({"layout": layout, "variant": variant, "wmode": wmode, "post_rope": post_rope,
               "draft_levels": draft_levels, "per_pos": per_pos, "cb": cb, "mu": mu, "sd": sd, "trained": trained})
    return st
