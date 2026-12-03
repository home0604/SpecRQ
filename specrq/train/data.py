"""Training data of the KV codebooks: the rqd_collect activation dumps and how the trainers sample from them.

Dumps (paths.acts, written once by experiments/26_magicvq/rqd_collect.py): meta.json (sequence list), rope.pt (HF rotary
cos / sin, fp32 angles, 40000 positions) and per (sequence, layer) s<idx>_L<l>.pt = {K, V: pre-RoPE bf16 [T, Hkv, D] of
every position, Q: pre-RoPE bf16 [n, H, D] of the sampled query positions, qpos [n]}.
  - rope / rope_table / rope_ext: HF rotate-half RoPE on [T, h, D] (fp32 tables of rope.pt, extended past 40000 with the
    same HF rotary module); cos_sin: the fp64-angle Llama-3.1 table (CPU, positions of a 128k context).
  - post-RoPE vs pre-RoPE: every current codebook is post-RoPE (K rotated at a random absolute offset, so the codebook
    sees the angles of long contexts); kmeans_samples(post_rope=False) keeps K pre-RoPE (same RNG draws).
  - block mean: x - m_b with m_b the mean of x's 128-token (nb) block, sinks (< SINKS) left out (specrq.vq.norm
    block_means; block_mean_seq = the vectorised [T, Hkv, D] form used inside the trainable quantizer).
  - sample_qpos: query positions of the e2e fine-tune (rqd_e2e sequences, paths.rqd_seqs).
Moved from experiments/26_magicvq/rqd_train.py (constants, rope, block_mean_seq, rope_table, rope_ext, load_wo),
experiments/44_vq_pos/pos_shift.py (llama3_inv_freq, cos_sin), experiments/26_magicvq/rqd_e2e.py (sample_qpos) and the
sampling part of experiments/50_vq_cbspace/cb_quality.py train_layer (kmeans_samples, normalise), restructure step 2d.
"""
from __future__ import annotations

import math

import torch

from specrq import paths as SP
from specrq.vq.norm import block_means

ACTS = SP.get("acts")
MODEL = SP.get("model")
SINKS, D, HKV, H, d = 16, 128, 8, 32, 8


def rope(x, cos, sin):
    """x [T, h, D] fp32, cos/sin [T, D] (HF rotate-half)."""
    c, s = cos[:, None], sin[:, None]
    return x * c + torch.cat((-x[..., D // 2:], x[..., :D // 2]), -1) * s


def block_mean_seq(x, N, skip=SINKS):
    """x [T, Hkv, D] at sequence positions 0 .. T-1 -> per-position mean of its block [kN, (k+1)N), positions < skip
    (exact sinks) left out of the means (= bmu_tau.block_means(x[None], N, 0, skip)[0], vectorised)."""
    T = x.shape[0]
    assert T > skip
    nb = -(-T // N)
    j = torch.arange(nb * N, device=x.device)
    w = ((j >= skip) & (j < T)).to(x.dtype)
    xp = x.new_zeros((nb * N,) + tuple(x.shape[1:]))
    xp[:T] = x
    m = (xp * w[:, None, None]).view(nb, N, *x.shape[1:]).sum(1) / w.view(nb, N).sum(1)[:, None, None]
    return m.repeat_interleave(N, 0)[:T]


def rope_table(n):
    """E11 H4: HF rotary cos / sin [n, D] (as rqd_collect's rope.pt = tau_eval M.cos_sin) for n > 40000 positions."""
    from transformers import AutoConfig
    from transformers.models.llama.modeling_llama import LlamaRotaryEmbedding
    emb = LlamaRotaryEmbedding(config=AutoConfig.from_pretrained(MODEL)).cuda()  # inv_freq built on CPU, as from_pretrained
    x = torch.zeros(1, 1, 1, device="cuda", dtype=torch.float32)
    c, s = emb(x, torch.arange(n, device="cuda")[None])
    return c[0], s[0]


def rope_ext(cos, sin, n):
    """E11 H4: rope.pt extended to n positions with the same HF rotary table (prefix checked against rope.pt)."""
    c, s = rope_table(n)
    e = max((c[:cos.shape[0]] - cos).abs().max().item(), (s[:sin.shape[0]] - sin).abs().max().item())
    print(f"rope table extended to {n}, max|d| vs rope.pt prefix {e:.2e}", flush=True)
    assert e < 1e-5, e
    return c, s


def load_wo(l):
    from safetensors import safe_open
    import glob
    key = f"model.layers.{l}.self_attn.o_proj.weight"
    for fn in sorted(glob.glob(f"{MODEL}/*.safetensors")):
        with safe_open(fn, "pt") as f:
            if key in f.keys():
                return f.get_tensor(key)
    raise KeyError(key)


def llama3_inv_freq():
    """Llama-3.1 'llama3' RoPE scaling (theta 5e5, factor 8, low 1, high 4, original 8192) -> scaled inv_freq [64]."""
    inv = 1.0 / (500000.0 ** (torch.arange(0, D, 2, dtype=torch.float64) / D))
    orig, fac, lo, hi = 8192, 8.0, 1.0, 4.0
    wl = 2 * math.pi / inv
    smooth = (orig / wl - lo) / (hi - lo)
    out = torch.where(wl > orig / lo, inv / fac, inv)
    mid = (wl <= orig / lo) & (wl >= orig / hi)
    return torch.where(mid, (1 - smooth) * inv / fac + smooth * inv, out)


INV = llama3_inv_freq()


def cos_sin(pos):
    ang = pos.double()[:, None] * INV[None]
    emb = torch.cat([ang, ang], -1)
    return emb.cos().float(), emb.sin().float()


def load_acts(idx, l):
    """the dump of sequence idx (meta['seqs'][i]['idx']), layer l"""
    return torch.load(f"{ACTS}/s{idx}_L{l}.pt")


def kmeans_samples(l, meta, heldout, ntok, gen, nb=128, max_pos=131072, post_rope=True):
    """k-means training rows of layer l: for every non-held-out sequence (in meta order) a RoPE offset
    ~ U[0, max_pos - T) and ntok random positions >= SINKS (both drawn from gen, in this order); K rotated at the offset
    (post_rope) and K / V minus their nb-token block mean. -> raw {0: K list, 1: V list} of [ntok, Hkv, D]."""
    raw = {0: [], 1: []}
    for i, s in enumerate(meta["seqs"]):
        if i in heldout:
            continue
        x = load_acts(s['idx'], l)
        T = x["K"].shape[0]
        off = int(torch.randint(0, max_pos - T, (1,), generator=gen))
        K = rope(x["K"].float(), *cos_sin(torch.arange(T) + off)) if post_rope else x["K"].float()
        V = x["V"].float()
        sel = SINKS + torch.randperm(T - SINKS, generator=gen)[:ntok]
        for kv, t in ((0, K), (1, V)):
            mb = block_means(t[None], nb, 0, SINKS)[0]
            raw[kv].append((t - mb)[sel])
    return raw


def normalise(raw, dev="cpu"):
    """raw rows -> (sd, zs): sd[kv] = the per-(head, channel) sd of the block-mean-removed rows (floored 1e-4),
    zs[kv] = rows / sd [N, Hkv, D] on dev (the space the k-means codebooks live in)."""
    zs = {0: [], 1: []}
    sd = {}
    for kv in (0, 1):
        r = torch.cat(raw[kv])  # [N, H, D]
        sd[kv] = r.std(0).clamp(min=1e-4).to(dev)
        zs[kv] = r.to(dev) / sd[kv]
    return sd, zs


def sample_qpos(seq, n, gen):
    T = len(seq["ids"])
    lo = max(T // 4, SINKS + 256)
    if seq["P"] < T:  # instruction sequence with the target's greedy output: half of the queries in the generated region
        g = torch.arange(seq["P"] - 1, T, dtype=torch.long)
        g = g[torch.randperm(g.numel(), generator=gen)[: n // 2]]
        r = torch.randint(lo, T, (n - g.numel(),), generator=gen)
        return torch.cat([g, r]).unique()
    return torch.randint(lo, T, (n,), generator=gen).unique()
