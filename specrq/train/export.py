"""Export of trained KV codebooks into the kvtau 'p' format (specrq.vq.format.p_dict), read by specrq.tau.quant.KVQuant
(+ BlockMuQuant with the 128-token block mean: E44_BMU="<tag>:128:KV", draft vqp<tag>b128kvL1+r128).

  export_km      kmeans.train_layer per-layer files (cb_quality --save_cb, <paths.cbq>/<run>/L<l>.pt, layers 0..31) ->
                 <out>/cb_km_<cfg lowercase><suffix>.pt per config (fp16 cb, mu = 0, sd = the sd of x - block mean),
                 K / V combo files cb_km_k<kcfg>v<vcfg><suffix>.pt; position-group configs expanded to per_pos tables
  check          CPU: one per-layer file through KVQuant (per_pos) + BlockMuQuant == kmeans.recon (the tau path)
  export_trained a gradient-trained file (finetune.merge / e2e.save_cb, --bmu 128) started from a k-means 'p' file ->
                 <out>/cb_<tag>.pt with the init file's keys, fp16 cb, mu = 0, the trained sd (export_h4 / export_o4)
  load_check     load a written file through KVQuant + BlockMuQuant(128, 'KV') on gaussian data of layer 14's sd
Moved from experiments/50_vq_cbspace/export_cb.py (config_st, check, the body of main), experiments/55_cb_objective/
export_h4.py and experiments/62_post_correct/export_o4.py (one function, their differences are parameters),
restructure step 2d; the drivers keep their CLIs.
"""
from __future__ import annotations

import glob
import hashlib
import math
import os
import re

import torch

from specrq import paths as SP
from specrq.vq.codec import pg_expand
from specrq.vq.format import p_dict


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
    from specrq.tau.quant import BlockMuQuant, KVQuant

    from . import kmeans as CQ
    from .data import ACTS, SINKS, cos_sin, rope
    import json
    p = torch.load(path, weights_only=False)
    l = int(re.search(r"L(\d+)\.pt$", path).group(1))
    assert p["args"].get("nb", 128) == 128
    meta = json.load(open(f"{ACTS}/meta.json"))
    x = torch.load(f"{ACTS}/s{meta['seqs'][10]['idx']}_L{l}.pt")
    T = x["K"].shape[0]
    K = rope(x["K"].float(), *cos_sin(torch.arange(T) + 114688))
    V = x["V"].float()
    tmp = os.path.join(os.environ.get("TMPDIR", SP.get("tmp")), "export_cb_check.pt")
    for n in (cfgs or list(p["cbs"])):
        d, Ks = p["configs"][n][0], p["configs"][n][1]
        cb, per_pos = config_st(p, n)
        st = {"d": d, "sizes": list(Ks), "layout": "hf", "per_pos": per_pos, "cb": [cb],
              "mu": [[torch.zeros_like(p["sd"][kv]).half() for kv in (0, 1)]], "sd": [[p["sd"][kv].half() for kv in (0, 1)]]}
        torch.save(st, tmp)
        q = BlockMuQuant(KVQuant(tmp, dev="cpu"), 128, "KV")
        q.keep_first = SINKS
        for kv, t in ((0, K), (1, V)):
            y = q.quant_pos(0, kv, t[None], [len(Ks)], 0)[len(Ks)][0]
            # cb_quality reference with the same fp16-rounded tables (group form, not the expanded one)
            ref_cb = [c.half().float() for c in p["cbs"][n][kv]]
            y0 = CQ.recon(t, p["sd"][kv].half().float(), ref_cb, d)
            dm = (y - y0).abs().max().item()
            rel = ((y - y0) ** 2).sum().sqrt().item() / ((t - y0) ** 2).sum().sqrt().item()
            print(f"[check L{l}] {n} {'K' if kv == 0 else 'V'} per_pos {per_pos} cb {tuple(cb[kv][0].shape)}: "
                  f"max |bmu - cb_quality| {dm:.2e}, rel to quant error {rel:.2e}, quant rel err "
                  f"{((t - y0)[SINKS:] ** 2).sum().sqrt().item() / (t[SINKS:] ** 2).sum().sqrt().item():.4f}", flush=True)
    os.remove(tmp)


def export_km(src, out, configs=None, tag_suffix="", combos=None):
    """per-layer k-means files of src (L0..L31.pt) -> one 'p' file per config (+ per K / V combo) in out; prints one
    line per file. configs: list (default: all in the per-layer files); combos: list of 'KCFG/VCFG'."""
    files = {int(re.search(r"L(\d+)\.pt$", f).group(1)): f for f in glob.glob(f"{src}/L*.pt")}
    L = sorted(files)
    assert L == list(range(32)), f"need layers 0..31, have {L}"
    per = [torch.load(files[l], weights_only=False) for l in L]
    cfgs = configs if configs else list(per[0]["cbs"])
    os.makedirs(out, exist_ok=True)
    for kc, vc in ([c.split("/") for c in combos] if combos else []):
        (dk, Kk, pk, shk), (dv, Kv, pv, shv) = per[0]["configs"][kc], per[0]["configs"][vc]
        assert not set(per[0].get("pos_groups", {})) & {kc, vc}, (kc, vc, "combos of position-group configs: not supported")
        assert dk == dv and len(Kk) == len(Kv) == 1, (kc, vc)  # the tau quantizer (kvtau KVQuant) takes one d
        tag = f"km_k{kc.lower()}v{vc.lower()}{tag_suffix}"
        st = p_dict(dk, [max(Kk[0], Kv[0])], sizes_kv=[list(Kk), list(Kv)], draft_levels=[1], per_pos=False,
                    cb=[[[p["cbs"][kc][0][0].half()], [p["cbs"][vc][1][0].half()]] for p in per],
                    mu=[[torch.zeros_like(p["sd"][kv]).half() for kv in (0, 1)] for p in per],
                    sd=[[p["sd"][kv].half() for kv in (0, 1)] for p in per],
                    trained={"tag": tag, "kind": f"kmeans+blockmean{per[0]['args'].get('nb', 128)} K {kc} / V {vc}",
                             "precision": [pk, pv], "head_shared": [shk, shv], "args": per[0]["args"]})
        path = f"{out}/cb_{tag}.pt"
        torch.save(st, path)
        print(path, "d", dk, "K", Kk, "V", Kv, "mean bits", (math.log2(Kk[0]) + math.log2(Kv[0])) / 2 / dk)
    for n in cfgs:
        d, Ks, prec, sh = per[0]["configs"][n]
        pieces = [config_st(p, n) for p in per]
        st = p_dict(d, list(Ks), draft_levels=list(range(1, len(Ks) + 1)), per_pos=pieces[0][1],
                    cb=[cb for cb, _ in pieces],
                    mu=[[torch.zeros_like(p["sd"][kv]).half() for kv in (0, 1)] for p in per],
                    sd=[[p["sd"][kv].half() for kv in (0, 1)] for p in per],
                    trained={"tag": f"km_{n.lower()}{tag_suffix}", "kind": f"kmeans+blockmean{per[0]['args'].get('nb', 128)}",
                             "precision": prec, "head_shared": sh, "args": per[0]["args"]})
        if per[0].get("pos_groups", {}).get(n):
            st["trained"]["pos_groups"] = per[0]["pos_groups"][n]
        path = f"{out}/cb_km_{n.lower()}{tag_suffix}.pt"  # lowercase: mv_common draft-name regex is [a-z0-9_]
        torch.save(st, path)
        print(path, "d", d, "K", Ks, "bits", sum(torch.tensor(k).log2().item() for k in Ks) / d)


def export_trained(src_path, init_path, tag, out_dir, kind_prefix, kind_default=None, note=None, check_init=False,
                   single_stage=False):
    """trained file src_path (cb / mu / sd per layer, started from the k-means 'p' file init_path, block mean 128)
    -> <out_dir>/cb_<tag>.pt: the init's keys, cb fp16 (all stages), mu = 0 fp16, sd = the trained sd fp16, trained =
    {tag, kind = kind_prefix + src kind (kind_default if absent) + '+blockmean128', loss, src, init[, note], best_step,
    args}. single_stage: assert 1 stage per side (export_h4); check_init: assert src['trained']['init'] == init_path
    (export_o4). note None = no 'note' key. -> (out path, src trained dict, number of stages)."""
    assert re.fullmatch(r"[a-z0-9_]+", tag), tag
    out = f"{out_dir}/cb_{tag}.pt"
    assert not os.path.exists(f"{out_dir}/cb_d8K256x2_post_cn_{tag}.pt"), "bmu_tau would pick the d8 path first"
    km = torch.load(init_path, weights_only=False)
    src = torch.load(src_path, weights_only=False)
    if check_init:
        assert src["trained"]["init"] == init_path, (src["trained"]["init"], init_path)
    nst = len(km["cb"][0][0])
    st = {k: v for k, v in km.items() if k not in ("cb", "mu", "sd", "trained")}
    for l in range(32):
        for kv in range(2):
            if single_stage:
                assert len(src["cb"][l][kv]) == 1 and tuple(src["cb"][l][kv][0].shape) == tuple(km["cb"][l][kv][0].shape)
            else:
                assert len(src["cb"][l][kv]) == nst
                assert all(tuple(x.shape) == tuple(y.shape) for x, y in zip(src["cb"][l][kv], km["cb"][l][kv]))
            assert float(src["mu"][l][kv].abs().max()) == 0.0, (l, kv, "global mu must stay 0 under the block mean")
    st["cb"] = [[[c.half() for c in src["cb"][l][kv]] for kv in range(2)] for l in range(32)]
    st["mu"] = [[torch.zeros_like(km["mu"][l][kv]).half() for kv in range(2)] for l in range(32)]
    st["sd"] = [[src["sd"][l][kv].half() for kv in range(2)] for l in range(32)]
    assert all(torch.isfinite(t).all() for x in st["cb"] for y in x for t in y)
    assert all(torch.isfinite(t).all() and (t > 0).all() for x in st["sd"] for t in x)
    tr = src.get("trained", {})
    st["trained"] = {"tag": tag, "kind": kind_prefix + str(tr.get("kind", kind_default)) + "+blockmean128",
                     "loss": tr.get("loss"), "src": src_path, "init": init_path,
                     **({"note": note} if note is not None else {}), "best_step": tr.get("best_step"), "args": tr.get("args")}
    torch.save(st, out)
    return out, tr, nst


def load_check(out, level):
    """load out through KVQuant + BlockMuQuant(128, 'KV') (keep_first 16), gaussian rows with layer 14's sd, read
    `level` stages; asserts finite and rel MSE < 1. -> (KVQuant, message list, sha256 of the file)."""
    from specrq.tau.quant import BlockMuQuant, KVQuant
    q = KVQuant(out, dev="cpu")
    g = torch.Generator().manual_seed(1)
    msg = []
    for kv in (0, 1):
        x = q.sd[14][kv] * torch.randn(1, 1000, 8, 128, generator=g)
        b = BlockMuQuant(q, 128, "KV")
        b.keep_first = 16
        r = b.quant_pos(14, kv, x, [level], 0)[level]
        rel = ((r - x)[:, 16:] ** 2).mean().item() / (x[:, 16:] ** 2).mean().item()
        assert torch.isfinite(r).all() and rel < 1.0
        msg.append(f"{'KV'[kv]} rel MSE (gaussian) {rel:.4f}")
    h = hashlib.sha256(open(out, "rb").read()).hexdigest()
    return q, msg, h
