"""Model side of the e2e spec-dec loop (restructure step 2b; moved from experiments/26_magicvq/e2e_real.py): bf16
Llama-3.1-8B-Instruct (paths.model) with Megatron-style TP shards, the decode forward and the prefill.

  * TP shards per rank: q-heads / kv-heads / MLP / lm_head vocab split by the world size; vocab-parallel embedding (one
    extra small all_reduce per forward); global greedy argmax by an int64 (value, -index) MAX all_reduce.
  * forward(m, tokens, attn): attn(qkv, l) is the attention Step of the call site (specrq.attn); the model code has no
    attention-kind branch.
  * prefill (per sequence, layer-wise): row-chunked GEMMs + one causal flash SDPA over the whole prompt, bf16 KV cache
    [L, 2, B, Hkv, T, D] (post-RoPE K), the last WIN RoPE'd queries per layer kept for selection drafts (qlast).
RANK / WORLD are set by the driver after the process group is up (read at call time).
"""
from __future__ import annotations

import json
import os
import time

import torch
import torch.distributed as dist
import torch.nn.functional as F

from specrq import paths as SP
from specrq.attn.base import WIN

MODEL = SP.get("model")
HID, D, NL, HQA, HKVA, INTER, VOCAB, EPS = 4096, 128, 32, 32, 8, 14336, 128256, 1e-5
EOS = {128001, 128008, 128009}
RANK, WORLD = 0, 1


def log(*a):
    if RANK == 0:
        print(time.strftime("%H:%M:%S"), *a, flush=True)


class Shard:
    def __init__(self):
        from safetensors import safe_open
        hq, hkv, inter, vs = HQA // WORLD, HKVA // WORLD, INTER // WORLD, VOCAB // WORLD
        self.hq, self.hkv, self.inter, self.vs, self.G = hq, hkv, inter, vs, hq // hkv
        self.rank = RANK  # this rank's kv-head range for the draft codebooks (specrq.attn)
        wm = json.load(open(f"{MODEL}/model.safetensors.index.json"))["weight_map"]
        fh = {}

        def sl(name):
            f = wm[name]
            if f not in fh:
                fh[f] = safe_open(f"{MODEL}/{f}", "pt", device="cpu")
            return fh[f].get_slice(name)
        r = RANK
        cu = lambda t: t.to(torch.bfloat16).cuda().contiguous()  # noqa: E731
        self.layers = []
        for l in range(NL):
            p = f"model.layers.{l}."
            q = sl(p + "self_attn.q_proj.weight")[r * hq * D:(r + 1) * hq * D]
            k = sl(p + "self_attn.k_proj.weight")[r * hkv * D:(r + 1) * hkv * D]
            v = sl(p + "self_attn.v_proj.weight")[r * hkv * D:(r + 1) * hkv * D]
            g = sl(p + "mlp.gate_proj.weight")[r * inter:(r + 1) * inter]
            u = sl(p + "mlp.up_proj.weight")[r * inter:(r + 1) * inter]
            self.layers.append({
                "qkv": cu(torch.cat([q, k, v])), "o": cu(sl(p + "self_attn.o_proj.weight")[:, r * hq * D:(r + 1) * hq * D]),
                "gu": cu(torch.cat([g, u])), "down": cu(sl(p + "mlp.down_proj.weight")[:, r * inter:(r + 1) * inter]),
                "n1": cu(sl(p + "input_layernorm.weight")[:]), "n2": cu(sl(p + "post_attention_layernorm.weight")[:])})
        self.embed = cu(sl("model.embed_tokens.weight")[r * vs:(r + 1) * vs])
        self.lm_head = cu(sl("lm_head.weight")[r * vs:(r + 1) * vs])
        self.norm = cu(sl("model.norm.weight")[:])
        from transformers import AutoConfig
        from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS
        cfg = AutoConfig.from_pretrained(MODEL)
        inv, sc = ROPE_INIT_FUNCTIONS["llama3"](cfg, "cuda")
        assert sc == 1.0
        self.inv = inv.float().contiguous()


def rms(x, w):
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + EPS)).to(x.dtype) * w


# B1 (opt-in, 11-29): MV_AR1=skip returns x without dist.all_reduce when the world size is 1. A 1-rank all_reduce is the
# identity, but captured in a CUDA graph it adds an NCCL fork / join, and the join node (the next kernel, _add_rms /
# rms) waits ~1.4-8 us (experiments/51_addrms_gap). Default: unchanged.
AR1_SKIP = os.environ.get("MV_AR1", "") == "skip"


def allreduce(x):
    if AR1_SKIP and WORLD == 1:
        return x
    dist.all_reduce(x)
    return x


def allreduce_max(x):
    if AR1_SKIP and WORLD == 1:
        return x
    dist.all_reduce(x, op=dist.ReduceOp.MAX)
    return x


def embed(m, tokens):
    loc = tokens - RANK * m.vs
    ok = (loc >= 0) & (loc < m.vs)
    e = F.embedding(loc.clamp(0, m.vs - 1), m.embed) * ok[:, None].to(torch.bfloat16)
    return allreduce(e)


IMAX = 2 ** 31 - 1


def gargmax(m, h):
    """global greedy argmax over the vocab shards; ties -> smallest index."""
    lg = rms(h, m.norm) @ m.lm_head.t()
    mx, ix = lg.float().max(-1)
    b = mx.view(torch.int32)
    key32 = torch.where(b >= 0, b, b ^ 0x7FFFFFFF).to(torch.int64)
    key = (key32 << 32) | (IMAX - (ix + RANK * m.vs)).to(torch.int64)
    allreduce_max(key)
    return IMAX - (key & 0xFFFFFFFF)


def layer_post(m, L, h, o):
    h = h + allreduce(o @ L["o"].t())
    gu = rms(h, L["n2"]) @ L["gu"].t()
    return h + allreduce((F.silu(gu[:, :m.inter]) * gu[:, m.inter:]) @ L["down"].t())


def forward(m, tokens, attn):
    h = embed(m, tokens)
    for l, L in enumerate(m.layers):
        qkv = rms(h, L["n1"]) @ L["qkv"].t()
        h = layer_post(m, L, h, attn(qkv, l))
    return gargmax(m, h)


@torch.no_grad()
def prefill(m, tc, b, ids, qlast, CH=4096):
    """one sequence: KV into tc[:, :, b, :, :P], last 32 RoPE'd queries per layer into qlast[l][b]; -> first token."""
    P = ids.shape[0]
    h = torch.cat([embed(m, ids[c:c + CH]) for c in range(0, P, CH)])
    ang = torch.arange(P, device="cuda").float()[:, None] * m.inv[None]
    cos, sin = torch.cat([ang.cos()] * 2, -1)[:, None], torch.cat([ang.sin()] * 2, -1)[:, None]
    del ang

    def rope(x, c0, c1):
        return x * cos[c0:c1] + torch.cat([-x[..., D // 2:], x[..., :D // 2]], -1) * sin[c0:c1]
    hq, hkv = m.hq, m.hkv
    qb = torch.empty(P, hq, D, device="cuda", dtype=torch.bfloat16)
    for l, L in enumerate(m.layers):
        for c0 in range(0, P, CH):
            c1 = min(P, c0 + CH)
            qkv = rms(h[c0:c1], L["n1"]) @ L["qkv"].t()
            qb[c0:c1] = rope(qkv[:, :hq * D].view(-1, hq, D).float(), c0, c1).to(torch.bfloat16)
            tc[l, 0, b, :, c0:c1] = rope(qkv[:, hq * D:(hq + hkv) * D].view(-1, hkv, D).float(), c0, c1).to(
                torch.bfloat16).transpose(0, 1)
            tc[l, 1, b, :, c0:c1] = qkv[:, (hq + hkv) * D:].view(-1, hkv, D).transpose(0, 1)
            del qkv
        qlast[l][b] = qb[P - WIN:].clone()
        K = tc[l, 0, b, :, :P].repeat_interleave(m.G, 0)[None]
        V = tc[l, 1, b, :, :P].repeat_interleave(m.G, 0)[None]
        o = F.scaled_dot_product_attention(qb.transpose(0, 1)[None], K, V, is_causal=True)[0].transpose(0, 1)
        del K, V
        o = o.reshape(P, hq * D)
        for c0 in range(0, P, CH):
            h[c0:c0 + CH] = layer_post(m, L, h[c0:c0 + CH], o[c0:c0 + CH])
        del o
    return gargmax(m, h[P - 1:P])[0]
