"""E7 long context, VQ draft tau drop at 128k: is it RoPE-position extrapolation of the post-RoPE K codebooks?

Position-shift test (no model forward, CPU): the stored held-out activations of rqd_collect (pre-RoPE K / V of every
position and pre-RoPE Q of sampled positions, 16k-token sequences) are rotated with the Llama-3.1 RoPE at positions
p + off for several offsets. The exact attention is offset-invariant (relative positions), so any change of the VQ error
with `off` is caused by the codebook seeing K at RoPE angles it was (or was not) trained on. The codebooks were trained
with positions <= 32768 (rqd_train / rqd_e2e: offset ~ U[0, 32768 - T)).
Per (layer, offset, level): attention-output error after o_proj (pooled ratio, sinks 16 + window R exact, as
rqd_train.eval_layer), K / V relative MSE, and K error per RoPE frequency band (by wavelength of the scaled frequency).
Usage: python experiments/44_vq_pos/pos_shift.py --out <json> [--layers 0,2,...] [--offs 0,16384,...] [--nq 256]
"""
import argparse
import json
import math
import os
import sys
import time

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "26_magicvq"))
import rqd_train as RT  # noqa: E402
from specrq import paths as SP  # noqa: E402  (repo root on sys.path via rqd_train)

D, HKV, d, SINKS = RT.D, RT.HKV, RT.d, RT.SINKS
CB = SP.get("cb_e2e")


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


def band_of_dims():
    """per head-dim (HF rotate-half: dims i and i + 64 share frequency i) wavelength band label."""
    wl = (2 * math.pi / INV).float()
    wl = torch.cat([wl, wl])
    return {"wl<8k": wl < 8192, "8k-32k": (wl >= 8192) & (wl < 32768), "32k-128k": (wl >= 32768) & (wl < 131072),
            ">=128k": wl >= 131072}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--cb", default=CB)
    ap.add_argument("--layers", default="0,2,5,8,11,14,17,20,23,26,29,31")
    ap.add_argument("--offs", default="0,16384,49152,81920,114688")
    ap.add_argument("--seqs", default="10,14,18", help="rqd_collect held-out sequences (last of pg19 / pile / wiki2)")
    ap.add_argument("--nq", type=int, default=256, help="queries per sequence (the last nq stored positions)")
    ap.add_argument("--R", type=int, default=128)
    ap.add_argument("--kmu", default="global", help="K centering variants: global (stored mu) and/or blockN (per-block mean)")
    a = ap.parse_args()
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "16")))
    t0 = time.time()
    # check the RoPE table against the stored one (positions < 40000)
    ref = torch.load(f"{RT.ACTS}/rope.pt", weights_only=True)
    c, s = cos_sin(torch.arange(ref["cos"].shape[0]))
    # the stored table (GPU, fp32 angles) drifts with position (~2.6e-3 at 40k); ours uses fp64 angles: check p < 4096
    rope_err = max((c[:4096] - ref["cos"][:4096].float()).abs().max().item(), (s[:4096] - ref["sin"][:4096].float()).abs().max().item())
    print("rope table max abs diff vs stored (p < 4096)", rope_err, flush=True)
    assert rope_err < 1e-3, rope_err
    st = torch.load(a.cb, map_location="cpu", weights_only=False)
    bands = band_of_dims()
    print({k: int(v.sum()) for k, v in bands.items()}, flush=True)
    meta = json.load(open(f"{RT.ACTS}/meta.json"))
    offs = [int(x) for x in a.offs.split(",")]
    kmus = a.kmu.split(",")
    rows = []
    for l in map(int, a.layers.split(",")):
        Wo = RT.load_wo(l).float()
        data = [torch.load(f"{RT.ACTS}/s{meta['seqs'][i]['idx']}_L{l}.pt") for i in map(int, a.seqs.split(","))]
        qK = [st["cb"][l][0][s_].float() for s_ in range(2)]
        qV = [st["cb"][l][1][s_].float() for s_ in range(2)]
        muK, sdK, muV, sdV = st["mu"][l][0].float(), st["sd"][l][0].float(), st["mu"][l][1].float(), st["sd"][l][1].float()
        Vrec = [encode(x["V"].float(), qV, muV, sdV, 2) for x in data]  # V has no RoPE: same for every offset
        for off in offs:
            keys = [(v, lv) for v in kmus for lv in (1, 2)]
            acc = {k: {"num": 0.0, "den": 0.0, "eK": [], "eV": [], "band": {b: [0.0, 0.0] for b in bands}} for k in keys}
            for x, Vr in zip(data, Vrec):
                T = x["K"].shape[0]
                cs = cos_sin(torch.arange(T) + off)
                K = RT.rope(x["K"].float(), *cs)
                V = x["V"].float()
                qp = x["qpos"][-a.nq:]
                cq = cos_sin(qp + off)
                q = RT.rope(x["Q"][-a.nq:].float(), *cq) / math.sqrt(D)
                hi = int(qp.max()) - a.R + 1
                for var in kmus:
                    if var == "global":
                        mu = muK
                    else:  # per-block K mean (blocks of N positions, per kv-head and channel) replaces the stored mu
                        N = int(var[5:])
                        mu = torch.cat([K[i:i + N].mean(0, keepdim=True).expand(min(N, T - i), -1, -1) for i in range(0, T, N)])
                    Krec = encode(K, qK, mu, sdK, 2)
                    for lv in (1, 2):
                        A = acc[(var, lv)]
                        Kh = torch.cat([K[:SINKS], Krec[lv - 1][SINKS:]])
                        Vh = torch.cat([V[:SINKS], Vr[lv - 1][SINKS:]])
                        n_, d_ = RT.attn_err(q, qp, K, V, Kh, Vh, a.R, Wo)
                        A["num"] += n_.item(); A["den"] += d_.item()
                        _, ek, ev = RT.mse_err(qp, K, V, Kh, Vh, a.R)
                        A["eK"].append(ek.item()); A["eV"].append(ev.item())
                        sl = slice(SINKS, hi)
                        e2 = ((Kh[sl] - K[sl]) ** 2).sum((0, 1))
                        k2 = (K[sl] ** 2).sum((0, 1))
                        for b, m in bands.items():
                            A["band"][b][0] += e2[m].sum().item(); A["band"][b][1] += k2[m].sum().item()
            for (var, lv) in keys:
                A = acc[(var, lv)]
                r = {"layer": l, "off": off, "pos_max": off + max(x["K"].shape[0] for x in data), "kmu": var, "level": lv,
                     "attn": A["num"] / A["den"], "mseK": sum(A["eK"]) / len(A["eK"]), "mseV": sum(A["eV"]) / len(A["eV"]),
                     "bandK": {b: v[0] / max(v[1], 1e-30) for b, v in A["band"].items()}}
                rows.append(r)
                print(json.dumps({k: (round(v, 5) if isinstance(v, float) else v) for k, v in r.items() if k != "bandK"}),
                      {b: round(v, 4) for b, v in r["bandK"].items()}, f"{time.time() - t0:.0f}s", flush=True)
        json.dump({"args": vars(a), "rope_check": rope_err, "rows": rows, "wall_s": time.time() - t0}, open(a.out, "w"), indent=1)
    print("saved", a.out, f"{time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
