"""Model access of the teacher-forced tau harness: the HF Llama modules driven layer by layer (moved from
experiments/26_magicvq/tau_eval.py M / rp and experiments/25_kvtau/kvtau_common.py rope, restructure step 2c).

  M(model)            q / k / v projections of a layer, o_proj + MLP (row chunks), final logits, RoPE tables
  rope(x, cos, sin)   HF rotate-half RoPE, x [B, T, H, D], cos / sin [B, T, D]
  rp(x, c, s)         rope of one sequence, x [T, H, D] fp32, c / s [T, D]
  EOS                 Llama-3.1 end tokens (<|end_of_text|>, <|eom_id|>, <|eot_id|>)
"""
from __future__ import annotations

import torch

EOS = {128001, 128008, 128009}


class M:
    def __init__(self, model):
        self.m, self.mm = model, model.model
        c = model.config
        self.H, self.Hkv, self.D = c.num_attention_heads, c.num_key_value_heads, c.hidden_size // c.num_attention_heads
        self.G = self.H // self.Hkv
        self.nl = c.num_hidden_layers

    def cos_sin(self, pos):
        x = torch.zeros(1, 1, 1, device=pos.device, dtype=torch.float32)
        c, s = self.mm.rotary_emb(x, pos[None])
        return c, s  # [1, T, D] fp32

    def qkv(self, layer, h):
        T = h.shape[0]
        x = layer.input_layernorm(h)
        a = layer.self_attn
        return (a.q_proj(x).view(T, self.H, self.D), a.k_proj(x).view(T, self.Hkv, self.D),
                a.v_proj(x).view(T, self.Hkv, self.D))

    def post(self, layer, h, o, chunk=2048):
        out = torch.empty_like(h)
        for i in range(0, h.shape[0], chunk):
            x = h[i:i + chunk] + layer.self_attn.o_proj(o[i:i + chunk])
            out[i:i + chunk] = x + layer.mlp(layer.post_attention_layernorm(x))
        return out

    def logits(self, h):
        return self.m.lm_head(self.mm.norm(h)).float()


def rope(x, cos, sin):
    """x [B, T, H, D]; cos/sin [B, T, D] (HF rotate-half convention)."""
    c, s = cos[:, :, None, :], sin[:, :, None, :]
    x1, x2 = x[..., : x.shape[-1] // 2], x[..., x.shape[-1] // 2:]
    return x * c + torch.cat((-x2, x1), -1) * s


def rp(x, c, s):
    """x [T, H, D] fp32, c/s [T, D] -> RoPE'd (HF rotate-half)."""
    return rope(x[None], c[None], s[None])[0]
