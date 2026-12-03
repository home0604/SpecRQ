"""Per-layer codebook mix (composition.independent, 12-01 finer-grained screen): one kvtau 'p'-format file whose layer l
takes its codebook (cb, mu, sd) from file B if l is in --layers_b, else from file A. Both files must have the same number of
stages (1-stage configs here: P0 d8 K256 / P12 d4 K256), layout and block-mean training (export_cb.py km files).
Different d per layer is written as st["d_layer"] (KVQuant opt-in, experiments/25_kvtau/kvtau_common.py).
Layer choice (--rank): by the per-layer proxy gain err(A) - err(B) of results/E10/vq_cbspace/quality_km32.json
(attention-output relative error 'attn', k-means + block mean 128, offset 114688): top-n (largest gain) or bottom-n.
Usage:
  python mix_cb.py --a cb_km_p0.pt --b cb_km_p12.pt --rank top --n 16 --tag km_mixa --out <dir>
  python mix_cb.py --a cb_km_p0.pt --b cb_km_p12.pt --layers_b 2-17 --tag km_mixc --out <dir>
Opt-in --pad_stages (12-02, e44up): A and B may have different stage counts (e.g. A = P12 1-stage, B = P16 d4 K256+K16).
The file gets B's stage sizes; the layers from the file with fewer stages get all-zero codebooks for the missing stages, so at
level = len(B sizes) they reconstruct bit-identically to their own level (the zero stage adds exact 0). 12-02 (e44tier):
under --pad_stages A and B may differ in d (a zero stage gets the layer's own d), and either file may itself be a mix
(its d_layer is used per layer), so 3-way tier mixes chain two calls (e.g. P0 / P12 mix, then P16 on top). Mean bits are
counted per layer from its non-zero stages. Configs missing from the proxy (e.g. P16) need --layers_b; their gain / err
entries are null.
"""
import argparse
import json
import math
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[2]
ap = argparse.ArgumentParser()
ap.add_argument("--a", required=True)
ap.add_argument("--b", required=True)
ap.add_argument("--cfg_a", default="P0")
ap.add_argument("--cfg_b", default="P12")
ap.add_argument("--layers_b", default=None, help="explicit list / ranges, e.g. 2-17 or 0,3,5")
ap.add_argument("--rank", choices=["top", "bottom"], default=None)
ap.add_argument("--n", type=int, default=16)
ap.add_argument("--proxy", default=str(REPO / "results/E10/vq_cbspace/quality_km32.json"))
ap.add_argument("--tag", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--pad_stages", action="store_true", help="allow different stage counts (zero-pad, see top)")
ap.add_argument("--meta_json", default=None, help="append the layer list + proxy values here")
a = ap.parse_args()

A, B = torch.load(a.a, weights_only=False), torch.load(a.b, weights_only=False)
NL = len(A["cb"])
if a.pad_stages:
    assert len(B["cb"]) == NL and A["layout"] == B["layout"] and len(A["sizes"]) <= len(B["sizes"])
    assert list(B["sizes"][:len(A["sizes"])]) == list(A["sizes"]) or len(A["sizes"]) == 1
    assert not A.get("per_pos") and not B.get("per_pos")
else:
    assert len(B["cb"]) == NL and A["layout"] == B["layout"] and len(A["sizes"]) == len(B["sizes"]) == 1, "1-stage files only"
err = {}
for r in json.load(open(a.proxy))["rows"]:
    if r["config"] in (a.cfg_a, a.cfg_b):
        err[(r["layer"], r["config"])] = r["attn"]
if a.pad_stages:
    assert a.layers_b or all((l, c) in err for l in range(NL) for c in (a.cfg_a, a.cfg_b)), "proxy lacks a config: give --layers_b"
    err = {(l, c): err.get((l, c)) for l in range(NL) for c in (a.cfg_a, a.cfg_b)}
gain = {l: (None if err[(l, a.cfg_a)] is None or err[(l, a.cfg_b)] is None else err[(l, a.cfg_a)] - err[(l, a.cfg_b)])
        for l in range(NL)}
if a.layers_b:
    lb = set()
    for part in a.layers_b.split(","):
        x, _, y = part.partition("-")
        lb |= set(range(int(x), int(y or x) + 1))
else:
    order = sorted(range(NL), key=lambda l: -gain[l])
    lb = set(order[:a.n] if a.rank == "top" else order[-a.n:])
lb = sorted(lb)
pick = lambda l: B if l in lb else A  # noqa: E731


def ld_(f, l):
    """layer l's sub-vector length in file f (its d_layer if it is a mix)"""
    return f["d_layer"][l] if f.get("d_layer") is not None else f["d"]


def lbits(f, l):
    """bits / element of layer l in file f: its non-zero stages (zero-padded stages carry no bits)"""
    return sum(math.log2(c.shape[1]) for c in f["cb"][l][0] if bool(c.abs().sum() > 0)) / ld_(f, l)


bits_a, bits_b = (sum(math.log2(c) for c in A["sizes"]) / A["d"], sum(math.log2(c) for c in B["sizes"]) / B["d"])
if a.pad_stages:
    mean_bits = sum(lbits(pick(l), l) for l in range(NL)) / NL
else:
    mean_bits = sum(bits_b if l in lb else bits_a for l in range(NL)) / NL


def cbs(l):
    """layer l's stage list; zero-padded to B's stage count under --pad_stages"""
    src = pick(l)["cb"][l]
    out = []
    for kv in range(2):
        st_l = list(src[kv])
        for s_ in range(len(st_l), len(B["sizes"])):
            z = B["cb"][l][kv][s_]
            st_l.append(torch.zeros(z.shape[0], z.shape[1], st_l[0].shape[-1], dtype=z.dtype))  # the layer's own d
        out.append(st_l)
    return out
st = {k: v for k, v in B.items() if k not in ("cb", "mu", "sd", "trained")}
st.update(d=B["d"], d_layer=[ld_(pick(l), l) for l in range(NL)], sizes=list(B["sizes"]),
          cb=[cbs(l) if a.pad_stages else pick(l)["cb"][l] for l in range(NL)], mu=[pick(l)["mu"][l] for l in range(NL)], sd=[pick(l)["sd"][l] for l in range(NL)],
          trained=dict(tag=a.tag, kind=f"per-layer mix: {a.cfg_b} in {len(lb)} layers, {a.cfg_a} elsewhere", layers_b=lb,
                       src_a=a.a, src_b=a.b, mean_bits=mean_bits))
out = Path(a.out) / f"cb_{a.tag}.pt"
torch.save(st, out)
rec = dict(tag=a.tag, cfg_a=a.cfg_a, cfg_b=a.cfg_b, layers_b=lb, mean_bits=mean_bits, rule=a.layers_b or f"{a.rank} {a.n} by gain",
           gain={l: gain[l] for l in range(NL)}, err_a={l: err[(l, a.cfg_a)] for l in range(NL)}, err_b={l: err[(l, a.cfg_b)] for l in range(NL)},
           proxy_sum=(None if any(err[(l, a.cfg_b if l in lb else a.cfg_a)] is None for l in range(NL))
                     else sum(err[(l, a.cfg_b if l in lb else a.cfg_a)] for l in range(NL))))
print(json.dumps({k: v for k, v in rec.items() if k not in ("gain", "err_a", "err_b")}))
if a.meta_json:
    m = json.load(open(a.meta_json)) if Path(a.meta_json).exists() else {}
    m[a.tag] = rec
    json.dump(m, open(a.meta_json, "w"), indent=1)
