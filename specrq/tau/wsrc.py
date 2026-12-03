"""Draft weight sources ('@<src>' suffix of a tau draft name, e.g. snapkv4096@w4): the draft's own forward (q / k / v,
o_proj, MLP) uses dense weights from another file (QuantSpec-style INT4, a weight-VQ prefix, ...); norms, embeddings and
lm_head stay the target's, and the context KV the draft reads is still the target's (bf16-weight) KV in the draft's
format. Moved from experiments/26_magicvq/v12_w4.py (WeightSource, _draft_layer), restructure step 2c; there the hook
was injected by re-executing tau_eval.tf_pass with two edited lines, here specrq.tau.tfpass calls draft_layer directly.

  SOURCES                 name -> WeightSource (safetensors of dense weights keyed model.layers.<l>.<sub>.<lin>) or
                          "target" (the target's own weights through the shadow layer: a hook check, must equal the
                          plain draft bit for bit)
  register(spec_str)      "w4=<file>,id=:target" (the V12_WSRC env format)
  draft_layer(l, layer, spec)  the target layer (no 'wsrc' in spec) or one shared GPU shadow decoder layer per source
                          loaded with layer l's source weights (cast to the layer dtype) and the target's norms
"""
from __future__ import annotations

import copy

import torch

LIN = {"q_proj": "self_attn", "k_proj": "self_attn", "v_proj": "self_attn", "o_proj": "self_attn",
       "gate_proj": "mlp", "up_proj": "mlp", "down_proj": "mlp"}


class WeightSource:
    def __init__(self, path):
        from safetensors import safe_open
        self.path = path
        self.f = safe_open(path, framework="pt", device="cpu")
        self.keys = set(self.f.keys())

    def get(self, name):
        return self.f.get_tensor(name)


SOURCES = {}
_SHADOW = {}  # src -> [shadow layer, loaded layer index]


def register(spec):
    """'name=path[,name=path ...]' (path ':target' = the target's own weights) -> SOURCES"""
    for item in spec.split(","):
        if item:
            k, _, p = item.partition("=")
            SOURCES[k] = "target" if p == ":target" else WeightSource(p)


def draft_layer(l, layer, spec):
    src = spec.get("wsrc")
    if src is None:
        return layer
    if src not in _SHADOW:
        _SHADOW[src] = [copy.deepcopy(layer), None]
    sh = _SHADOW[src]
    if sh[1] != l:
        lw = sh[0]
        with torch.no_grad():
            lw.input_layernorm.weight.copy_(layer.input_layernorm.weight)
            lw.post_attention_layernorm.weight.copy_(layer.post_attention_layernorm.weight)
            for lin, sub in LIN.items():
                dst = getattr(getattr(lw, sub), lin).weight
                if SOURCES[src] == "target":  # hook check: the target's own weights through the shadow layer
                    w = getattr(getattr(layer, sub), lin).weight
                else:
                    w = SOURCES[src].get(f"model.layers.{l}.{sub}.{lin}")
                assert w.shape == dst.shape, (l, lin, w.shape, dst.shape)
                dst.copy_(w.to(dst.device).to(dst.dtype))
                b = getattr(getattr(layer, sub), lin).bias
                assert b is None, "bias not handled"
        sh[1] = l
    return sh[0]
