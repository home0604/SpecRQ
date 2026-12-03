"""Target side of the tau harness: bf16 prefill (SDPA) with the SnapKV selection, greedy AR generation (bf16 KV), and the
multi-turn follow-up prefill on top of a cached KV. Moved from experiments/26_magicvq/tau_eval.py (snap_select,
prefill_and_generate) and mt_tau.py (extend_and_generate), restructure step 2c; the selection state is an explicit dict
(new_snap) instead of the module global tau_eval.SNAP (tau_eval.py keeps that global for its importers).

snap dict: maxb (largest SnapKV budget of the run, 0 = no selection), win 32 / ks 5 (MagicDec Engine / SnapKV defaults),
idx (per layer [Hkv, maxb - win] indices, set by the prefill), p0 (optional, multi-turn: the turn-1 prompt length the
selection was made at; the bf16 SnapKV window then starts at p0 - win; unset / None = the current P).
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from .attend import attend
from .model import EOS, rp


def new_snap(maxb=0):
    return {"maxb": maxb, "win": 32, "ks": 5, "idx": []}


@torch.no_grad()
def snap_select(f, qr, kr, P, snap):
    """MagicDec / SnapKV prefill selection for one layer: softmax rows of the last `win` prompt queries over all prompt
    keys (causal inside the window), summed over the window rows, avg-pooled (kernel 5) over keys < P - win, summed
    over the G query heads of each kv-group; returns sorted top indices [Hkv, maxb - win] (prefix = smaller budget)."""
    w, ks = snap["win"], snap["ks"]
    q = qr[P - w:].float() / math.sqrt(f.D)  # [w, H, D]
    k = kr.float()  # [P, Hkv, D]
    sc = torch.einsum("wkgd,tkd->kgwt", q.view(w, f.Hkv, f.G, f.D), k).reshape(f.H, w, P)  # [H, w, P]
    jj = torch.arange(P, device=q.device)
    sc.masked_fill_(jj[None, None, :] > (P - w + torch.arange(w, device=q.device))[None, :, None], float("-inf"))
    a = sc.softmax(-1)[..., : P - w].sum(1)  # [H, P - w]
    a = F.avg_pool1d(a[:, None], kernel_size=ks, padding=ks // 2, stride=1)[:, 0]
    a = a.view(f.Hkv, f.G, -1).sum(1)
    return a.topk(min(snap["maxb"] - w, P - w), -1).indices  # [Hkv, n]


@torch.no_grad()
def prefill_and_generate(f, ids, gen, Kst, Vst, cs, snap=None):
    """ids [P] -> path (list of gen token ids). Kst/Vst [nl] of [P+gen, Hkv, D] bf16 (pre-RoPE K, V) filled for 0..P-1
    by prefill and P.. by AR decode. snap (new_snap) with maxb > 0: the SnapKV selection of every layer -> snap['idx']."""
    P = ids.shape[0]
    cos, sin = cs
    h = f.mm.embed_tokens(ids)
    for l, layer in enumerate(f.mm.layers):
        q, k, v = f.qkv(layer, h)
        Kst[l][:P], Vst[l][:P] = k, v
        qr = rp(q.float(), cos[0, :P], sin[0, :P]).to(torch.bfloat16)
        kr = rp(k.float(), cos[0, :P], sin[0, :P]).to(torch.bfloat16)
        o = F.scaled_dot_product_attention(qr.transpose(0, 1)[None], kr.repeat_interleave(f.G, 1).transpose(0, 1)[None],
                                           v.repeat_interleave(f.G, 1).transpose(0, 1)[None], is_causal=True)[0].transpose(0, 1)
        if snap is not None and snap["maxb"]:
            if l == 0:
                snap["idx"] = []
            snap["idx"].append(snap_select(f, qr, kr, P, snap))
        h = f.post(layer, h, o.view(P, -1))
    if gen == 0:
        return []
    nxt = f.logits(h[-1:]).argmax(-1)
    path = [nxt.item()]
    del h
    for t in range(gen - 1):
        if path[-1] in EOS:
            break
        p = P + t
        h = f.mm.embed_tokens(nxt)
        for l, layer in enumerate(f.mm.layers):
            q, k, v = f.qkv(layer, h)
            Kst[l][p], Vst[l][p] = k[0], v[0]
            qr = rp(q.float(), cos[0, p:p + 1], sin[0, p:p + 1]).to(torch.bfloat16)  # [1,H,D]
            kr = rp(Kst[l][:p + 1].float(), cos[0, :p + 1], sin[0, :p + 1]).to(torch.bfloat16)
            qq = qr.view(f.Hkv, f.G, f.D)[None]  # [1,Hkv,G,D]
            o = F.scaled_dot_product_attention(qq, kr.transpose(0, 1)[None], Vst[l][:p + 1].transpose(0, 1)[None])
            h = f.post(layer, h, o.reshape(1, -1))
        nxt = f.logits(h).argmax(-1)
        path.append(nxt.item())
    return path


@torch.no_grad()
def extend_and_generate(f, new_ids, p0, gen, Kst, Vst, cs):
    """Append new_ids at positions p0 .. p0+n-1 on top of the cached target KV Kst/Vst[:p0] (target bf16 weights;
    attention in fp32 as tf_pass's target), then greedy AR decode of up to gen tokens (decode loop = copy of
    prefill_and_generate's). Returns path."""
    n = len(new_ids)
    P = p0 + n
    cos, sin = cs[0][0], cs[1][0]
    dev = Kst[0].device
    scale = 1.0 / math.sqrt(f.D)
    h = f.mm.embed_tokens(torch.tensor(new_ids, device=dev))
    ipos = torch.arange(p0, P, device=dev)
    jall = torch.arange(P, device=dev)
    for l, layer in enumerate(f.mm.layers):
        q, k, v = f.qkv(layer, h)
        Kst[l][p0:P], Vst[l][p0:P] = k, v
        Kx = rp(Kst[l][:P].float(), cos[:P], sin[:P])
        qt = rp(q.float(), cos[p0:P], sin[p0:P]) * scale
        o = attend(qt, [(Kx, Vst[l][:P].float(), lambda i0, i1: jall[None, :] <= ipos[i0:i1, None])])
        h = f.post(layer, h, o.to(torch.bfloat16).view(n, -1))
        del Kx
    if gen == 0:
        return []
    nxt = f.logits(h[-1:]).argmax(-1)
    path = [nxt.item()]
    del h
    cos, sin = cs
    for t in range(gen - 1):  # --- copy of prefill_and_generate's decode loop
        if path[-1] in EOS:
            break
        p = P + t
        h = f.mm.embed_tokens(nxt)
        for l, layer in enumerate(f.mm.layers):
            q, k, v = f.qkv(layer, h)
            Kst[l][p], Vst[l][p] = k[0], v[0]
            qr = rp(q.float(), cos[0, p:p + 1], sin[0, p:p + 1]).to(torch.bfloat16)
            kr = rp(Kst[l][:p + 1].float(), cos[0, :p + 1], sin[0, :p + 1]).to(torch.bfloat16)
            qq = qr.view(f.Hkv, f.G, f.D)[None]
            o = F.scaled_dot_product_attention(qq, kr.transpose(0, 1)[None], Vst[l][:p + 1].transpose(0, 1)[None])
            h = f.post(layer, h, o.reshape(1, -1))
        nxt = f.logits(h).argmax(-1)
        path.append(nxt.item())
    return path
