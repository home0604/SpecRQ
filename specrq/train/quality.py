"""Proxy quality of KV codebooks on the held-out dumps (what cb_quality.py reports and the trainers hold out on).

  attn_err   attention-output error after o_proj: queries q at positions i attend over keys j <= i with exact KV for
             j < SINKS and j > i - R, the coded KV otherwise; returns (sum ||(o_hat - o) W_o^T||^2, sum ||o W_o^T||^2)
             (pooled ratio = num / den; the 'attn' column and the layer-local fine-tune objective)
  mse_err    relative K / V reconstruction error over the VQ-read positions [SINKS, max(qpos) - R]
  encode     greedy residual 'p'-format recon with a global mu / sd (d 8, CPU; the e2e-codebook anchors)
  kivi / e2e_recons   cb_quality's anchors (KIVI-2 g128; the e2e-trained d8 codebook, global / block mean, fp16 / fp8)
  proxy_acc  one (layer, RoPE offset) of cb_quality: per config / K-V combo / anchor the summed attn num / den and the
             per-sequence mseK / mseV (rows = attn num / den, mean mseK, mean mseV)
Moved from experiments/26_magicvq/rqd_train.py (attn_err, mse_err), experiments/44_vq_pos/pos_shift.py (encode) and
experiments/50_vq_cbspace/cb_quality.py (kivi, e2e_recons, the per-offset loop of main), restructure step 2d.
"""
from __future__ import annotations

import math

import torch

from specrq.vq.norm import block_means

from .data import D, H, HKV, SINKS, cos_sin, d, rope
from .kmeans import CONFIGS, NB, bits, fp8, recon


def attn_err(q, qpos, K, V, Kh, Vh, R, Wo, oref=None, chunk=128):
    """q [n, H, D] post-RoPE scaled, qpos [n] (absolute, offset-free), K/V exact post-RoPE [T, Hkv, D], Kh/Vh VQ.
    Returns (sum ||err Wo^T||^2, sum ||o Wo^T||^2) over the n queries."""
    T = K.shape[0]
    G = H // HKV
    jj = torch.arange(T, device=q.device)
    num = den = 0.0
    Kt, Kht = K.permute(1, 2, 0), Kh.permute(1, 2, 0)  # [Hkv, D, T]
    Vt, Vht = V.permute(1, 0, 2), Vh.permute(1, 0, 2)  # [Hkv, T, D]
    for i0 in range(0, q.shape[0], chunk):
        qq = q[i0:i0 + chunk]
        n = qq.shape[0]
        ip = qpos[i0:i0 + chunk]
        qg = qq.view(n, HKV, G, D).permute(1, 2, 0, 3).reshape(HKV, G * n, D)
        causal = (jj[None, :] <= ip[:, None])  # [n, T]
        exact = (jj[None, :] < SINKS) | (jj[None, :] > ip[:, None] - max(R, 1))
        with torch.no_grad():
            se = torch.bmm(qg, Kt).view(HKV, G, n, T).masked_fill(~causal, float("-inf"))
            o = torch.bmm(se.softmax(-1).view(HKV, G * n, T), Vt).view(HKV, G, n, D)
            y = (o.permute(2, 0, 1, 3).reshape(n, H * D) @ Wo.t())
        sq = torch.bmm(qg, Kht).view(HKV, G, n, T)
        s = torch.where(exact, se, sq).masked_fill(~causal, float("-inf"))
        p = s.softmax(-1)
        pe = (p * exact).view(HKV, G * n, T)
        pq = (p * (~exact)).view(HKV, G * n, T)
        oh = (torch.bmm(pe, Vt) + torch.bmm(pq, Vht)).view(HKV, G, n, D)
        e = (oh.permute(2, 0, 1, 3).reshape(n, H * D) - o.permute(2, 0, 1, 3).reshape(n, H * D)) @ Wo.t()
        num = num + (e * e).sum()
        den = den + (y * y).sum()
    return num, den


def mse_err(qpos, K, V, Kh, Vh, R):
    """relative K / V reconstruction error over the VQ-read positions [SINKS, max(qpos) - R] (R = 0: max(qpos) - 1)."""
    hi = int(qpos.max()) - max(R, 1) + 1
    sl = slice(SINKS, max(SINKS + 1, hi))
    eK = ((Kh[sl] - K[sl]) ** 2).sum() / (K[sl] ** 2).sum()
    eV = ((Vh[sl] - V[sl]) ** 2).sum() / (V[sl] ** 2).sum()
    return eK + eV, eK.detach(), eV.detach()


def encode(x, cbs, mu, sd, level):
    """x [T, Hkv, D] -> list of recons after stage 1..level (greedy residual, 'p' format), CPU."""
    T = x.shape[0]
    xs = ((x - mu) / sd).permute(1, 0, 2).reshape(HKV, T * (D // d), d)
    r, acc, outs = xs.clone(), 0, []
    for s in range(level):
        cb = cbs[s].float()
        cn = (cb * cb).sum(-1)
        c = torch.empty(r.shape[:2], dtype=torch.long)
        for i in range(0, r.shape[1], 1 << 16):
            c[:, i:i + (1 << 16)] = (cn[:, None] - 2 * torch.bmm(r[:, i:i + (1 << 16)], cb.transpose(1, 2))).argmin(-1)
        sel = torch.gather(cb, 1, c[..., None].expand(-1, -1, d))
        acc = acc + sel
        r = r - sel
        outs.append(acc.reshape(HKV, T, D).permute(1, 0, 2) * sd + mu)
    return outs


def kivi(x, kv):
    from specrq.tau.quant import kivi_fake
    y = kivi_fake(x, 2, kv, 128)
    y[:SINKS] = x[:SINKS]
    return y


def e2e_recons(x, kv, st, l, level, mode, cos_sin_pos=None, nb=NB):
    """the e2e-trained 'p' codebook: mode 'global' (its mu / sd), 'bmu' (block mean replaces mu), + '_f8' rounding."""
    cbs = [st["cb"][l][kv][s_].float() for s_ in range(2)]
    if mode.endswith("_f8"):
        cbs = [fp8(c) for c in cbs]
    mu, sdv = st["mu"][l][kv].float(), st["sd"][l][kv].float()
    if mode.startswith("bmu"):
        mu = block_means(x[None], nb, 0, SINKS)[0]
    y = encode(x, cbs, mu, sdv, level)[level - 1]
    y[:SINKS] = x[:SINKS]
    return y


def proxy_acc(l, data, off, cfgs, sd, cbs, pairs, nq, R, Wo, dev, st=None, nb=NB):
    """cb_quality, one (layer l, RoPE offset off): data = the held-out dumps of layer l, cbs / sd from
    kmeans.train_layer, pairs = (K config, V config) combos, st = the e2e codebook dict for the anchors (None: no
    anchors). -> {name: {num, den, mK, mV, bits}} in insertion order (configs, combos, anchors)."""
    acc = {}
    for x in data:
        T = x["K"].shape[0]
        K = rope(x["K"].float(), *cos_sin(torch.arange(T) + off)).to(dev)
        V = x["V"].float().to(dev)
        qp = x["qpos"][-nq:]
        q = (rope(x["Q"][-nq:].float(), *cos_sin(qp + off)) / math.sqrt(D)).to(dev)
        qp = qp.to(dev)
        rec = {}
        for name in cfgs:
            dd = CONFIGS[name][0]
            rec[name] = (recon(K, sd[0], cbs[name][0], dd, nb), recon(V, sd[1], cbs[name][1], dd, nb))
        ev = {n: (rec[n], bits(CONFIGS[n])) for n in cfgs}
        for kc, vc in pairs:
            if kc in rec and vc in rec:
                ev[f"K{kc}/V{vc}"] = ((rec[kc][0], rec[vc][1]), (bits(CONFIGS[kc]) + bits(CONFIGS[vc])) / 2)
        if st is not None:
            ev["KIVI-2 g128"] = ((kivi(K, 0), kivi(V, 1)), 2.0)  # + 0.25 side info
        for lv in ((1, 2) if st is not None else ()):
            for mode in ("global", "bmu", "global_f8", "bmu_f8"):
                ev[f"e2e L{lv} {mode}"] = ((e2e_recons(K, 0, st, l, lv, mode, nb=nb),
                                            e2e_recons(V, 1, st, l, lv, mode, nb=nb)), float(lv))
        for n, ((Kh, Vh), b) in ev.items():
            n_, d_ = attn_err(q, qp, K, V, Kh, Vh, R, Wo)
            _, ek, evv = mse_err(qp, K, V, Kh, Vh, R)
            A = acc.setdefault(n, {"num": 0.0, "den": 0.0, "mK": [], "mV": [], "bits": b})
            A["num"] += n_.item(); A["den"] += d_.item(); A["mK"].append(ek.item()); A["mV"].append(evv.item())
    return acc
