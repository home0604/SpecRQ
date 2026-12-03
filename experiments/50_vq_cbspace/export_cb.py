"""Assemble the per-layer k-means codebooks of cb_quality.py --save_cb into kvtau 'p'-format files (one per config),
for tau runs with bmu_tau.py block-mean formats (E44_BMU="<tag>:128:KV").

File layout = cb_d8K256x2_post_cn_*.pt: d, sizes, layout 'hf', post_rope True, cb[l][kv][stage] fp16 [Hkv, K_s, d],
mu[l][kv] = 0 [Hkv, 128], sd[l][kv] = the sd of (x - block mean) on the training tokens. With BlockMuQuant (block 128,
K and V) the codebook then sees (x - m_b) / sd, exactly as cb_quality trained and evaluated it.
Output: <outdir>/cb_km_<cfg lowercase>.pt (bmu_tau tag 'km_<cfg lowercase>', e.g. km_p12).
Position-group configs (cb_quality '<base>pg<g>' / '<base>pgK<g>', per-layer file key 'pos_groups'): each [H, g, K, d]
group codebook is expanded to its D / d positions (duplicated) and written with per_pos True, cb [H * D / d, K, d]
(index h * D / d + p, the KVQuant per_pos order); both sides are expanded (a side with g = 1 repeats its per-head table).
Usage (paths.* = configs/defaults.toml [paths], e.g. python3 tools/cfg.py --get paths.cbq):
       python experiments/50_vq_cbspace/export_cb.py --src <paths.cbq>/km --out <paths.cb_dir>
       python experiments/50_vq_cbspace/export_cb.py --check <paths.cbq>/km_pg/L2.pt --configs P12pg8
         (CPU: encode / decode one layer through bmu_tau's BlockMuQuant + KVQuant per_pos path == cb_quality's recon)
"""
import argparse
import math
import glob
import os
import re
import sys

import torch

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")))  # repo root
from specrq import paths as SP  # noqa: E402  (configs/defaults.toml [paths])


def pg_expand(c, d, D=128):
    """[H, g, K, d] group codebook -> [H * D / d, K, d] per-position codebook (group j repeated for its positions)."""
    H, g, K, _ = c.shape
    P = D // d
    return c.repeat_interleave(P // g, dim=1).reshape(H * P, K, d)


def config_st(p, n):
    """one config of a per-layer cb_quality file -> the per-layer pieces of the export: (cb [kv][stage], per_pos)"""
    d = p["configs"][n][0]
    pg = p.get("pos_groups", {}).get(n)
    if pg:
        return [[pg_expand(c, d).half() for c in p["cbs"][n][kv]] for kv in (0, 1)], True
    return [[c.half() for c in p["cbs"][n][kv]] for kv in (0, 1)], False


def check(path, cfgs):
    """CPU: one layer of cb_quality output, exported as main() does (fp16 cb / sd), through kvtau KVQuant (per_pos) +
    bmu_tau BlockMuQuant (block 128, KV, keep_first 16) == cb_quality.recon with the same fp16-rounded cb / sd."""
    import sys
    here = os.path.dirname(os.path.abspath(__file__))
    for sub in ("25_kvtau", "26_magicvq", "44_vq_pos"):
        sys.path.insert(0, os.path.join(here, "..", sub))
    sys.path.insert(0, here)
    import cb_quality as CQ
    import rqd_train as RT
    from pos_shift import cos_sin
    from kvtau_common import KVQuant
    from bmu_tau import BlockMuQuant
    import json
    import math
    p = torch.load(path, weights_only=False)
    l = int(re.search(r"L(\d+)\.pt$", path).group(1))
    assert p["args"].get("nb", 128) == 128
    meta = json.load(open(f"{RT.ACTS}/meta.json"))
    x = torch.load(f"{RT.ACTS}/s{meta['seqs'][10]['idx']}_L{l}.pt")
    T = x["K"].shape[0]
    K = RT.rope(x["K"].float(), *cos_sin(torch.arange(T) + 114688))
    V = x["V"].float()
    tmp = os.path.join(os.environ.get("TMPDIR", SP.get("tmp")), "export_cb_check.pt")
    for n in (cfgs or list(p["cbs"])):
        d, Ks = p["configs"][n][0], p["configs"][n][1]
        cb, per_pos = config_st(p, n)
        st = {"d": d, "sizes": list(Ks), "layout": "hf", "per_pos": per_pos, "cb": [cb],
              "mu": [[torch.zeros_like(p["sd"][kv]).half() for kv in (0, 1)]], "sd": [[p["sd"][kv].half() for kv in (0, 1)]]}
        torch.save(st, tmp)
        q = BlockMuQuant(KVQuant(tmp, dev="cpu"), 128, "KV")
        q.keep_first = CQ.SINKS
        for kv, t in ((0, K), (1, V)):
            y = q.quant_pos(0, kv, t[None], [len(Ks)], 0)[len(Ks)][0]
            # cb_quality reference with the same fp16-rounded tables (group form, not the expanded one)
            ref_cb = [c.half().float() for c in p["cbs"][n][kv]]
            y0 = CQ.recon(t, p["sd"][kv].half().float(), ref_cb, d)
            dm = (y - y0).abs().max().item()
            rel = ((y - y0) ** 2).sum().sqrt().item() / ((t - y0) ** 2).sum().sqrt().item()
            print(f"[check L{l}] {n} {'K' if kv == 0 else 'V'} per_pos {per_pos} cb {tuple(cb[kv][0].shape)}: "
                  f"max |bmu - cb_quality| {dm:.2e}, rel to quant error {rel:.2e}, quant rel err "
                  f"{((t - y0)[CQ.SINKS:] ** 2).sum().sqrt().item() / (t[CQ.SINKS:] ** 2).sum().sqrt().item():.4f}", flush=True)
    os.remove(tmp)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src")
    ap.add_argument("--out")
    ap.add_argument("--configs", default=None, help="comma list (default: all in the per-layer files)")
    ap.add_argument("--tag_suffix", default="", help="appended to the tag, e.g. n64 for a block-size sweep (default none)")
    ap.add_argument("--combos", default=None, help="comma list of K/V combos 'KCFG/VCFG' (same d, e.g. P15/P13): one file per "
                    "combo, K side from KCFG, V side from VCFG, tag km_k<kcfg>v<vcfg><suffix> (12-01 codebook-axes study)")
    ap.add_argument("--check", default=None, help="one per-layer file: CPU equality check of the tau path (see Usage)")
    a = ap.parse_args()
    if a.check:
        return check(a.check, a.configs.split(",") if a.configs else None)
    assert a.src and a.out, "--src and --out are required (except with --check)"
    files = {int(re.search(r"L(\d+)\.pt$", f).group(1)): f for f in glob.glob(f"{a.src}/L*.pt")}
    L = sorted(files)
    assert L == list(range(32)), f"need layers 0..31, have {L}"
    per = [torch.load(files[l], weights_only=False) for l in L]
    cfgs = a.configs.split(",") if a.configs else list(per[0]["cbs"])
    os.makedirs(a.out, exist_ok=True)
    for kc, vc in ([c.split("/") for c in a.combos.split(",")] if a.combos else []):
        (dk, Kk, pk, shk), (dv, Kv, pv, shv) = per[0]["configs"][kc], per[0]["configs"][vc]
        assert not set(per[0].get("pos_groups", {})) & {kc, vc}, (kc, vc, "combos of position-group configs: not supported")
        assert dk == dv and len(Kk) == len(Kv) == 1, (kc, vc)  # the tau quantizer (kvtau KVQuant) takes one d
        tag = f"km_k{kc.lower()}v{vc.lower()}{a.tag_suffix}"
        st = {"d": dk, "sizes": [max(Kk[0], Kv[0])], "sizes_kv": [list(Kk), list(Kv)], "layout": "hf", "variant": "greedy",
              "wmode": "bf16", "post_rope": True, "draft_levels": [1], "per_pos": False,
              "cb": [[[p["cbs"][kc][0][0].half()], [p["cbs"][vc][1][0].half()]] for p in per],
              "mu": [[torch.zeros_like(p["sd"][kv]).half() for kv in (0, 1)] for p in per],
              "sd": [[p["sd"][kv].half() for kv in (0, 1)] for p in per],
              "trained": {"tag": tag, "kind": f"kmeans+blockmean{per[0]['args'].get('nb', 128)} K {kc} / V {vc}",
                          "precision": [pk, pv], "head_shared": [shk, shv], "args": per[0]["args"]}}
        path = f"{a.out}/cb_{tag}.pt"
        torch.save(st, path)
        print(path, "d", dk, "K", Kk, "V", Kv, "mean bits", (math.log2(Kk[0]) + math.log2(Kv[0])) / 2 / dk)
    for n in cfgs:
        d, Ks, prec, sh = per[0]["configs"][n]
        pieces = [config_st(p, n) for p in per]
        st = {"d": d, "sizes": list(Ks), "layout": "hf", "variant": "greedy", "wmode": "bf16", "post_rope": True,
              "draft_levels": list(range(1, len(Ks) + 1)), "per_pos": pieces[0][1],
              "cb": [cb for cb, _ in pieces],
              "mu": [[torch.zeros_like(p["sd"][kv]).half() for kv in (0, 1)] for p in per],
              "sd": [[p["sd"][kv].half() for kv in (0, 1)] for p in per],
              "trained": {"tag": f"km_{n.lower()}{a.tag_suffix}", "kind": f"kmeans+blockmean{per[0]['args'].get('nb', 128)}", "precision": prec, "head_shared": sh,
                          "args": per[0]["args"]}}
        if per[0].get("pos_groups", {}).get(n):
            st["trained"]["pos_groups"] = per[0]["pos_groups"][n]
        path = f"{a.out}/cb_km_{n.lower()}{a.tag_suffix}.pt"  # lowercase: mv_common draft-name regex is [a-z0-9_]
        torch.save(st, path)
        print(path, "d", d, "K", Ks, "bits", sum(torch.tensor(k).log2().item() for k in Ks) / d)


if __name__ == "__main__":
    main()
