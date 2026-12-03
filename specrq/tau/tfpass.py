"""Teacher-forced pass of the tau harness (moved from experiments/26_magicvq/tau_eval.py tf_pass, restructure step 2c).

Over the target's greedy path, layer by layer: the target's verify-mode attention (exact bf16 KV, fp32 attention) and,
for every draft, G parallel "streams" (stream m = draft step m of a round, views.py round semantics) batched as one
[G * N] forward (A63: the batch shape changes bf16 numerics; the G-stream layout is kept as it was). What a draft reads
comes only from its view (views.py): the shared group context (one per VQ format / KIVI setting and layer, freed after
the group), the draft's own in-round K / V (view.own_kv) and the attention parts of each step (view.reference_kv). A
draft with an '@<src>' weight source runs its forward through wsrc.draft_layer (the target layer otherwise).
"""
from __future__ import annotations

import math
import time

import torch
import torch.nn.functional as F

from . import views as V
from . import wsrc
from .model import rope, rp


@torch.no_grad()
def tf_pass(f, ids_full, P, Kst, Vst, cs, views, G, metrics=False, *, snap, times=None, attend=None):
    """Teacher-forced pass over the generated region (query positions P .. P+N-1, N = len(ids_full) - P - 1).
    views: name -> views.View. Returns target argmax [N] and per draft predictions [G, N] (argmax); with metrics=True
    the step-1 draft (stream 0) vs target NLL / KL / TV / top-1 sums instead. times: optional {group key: seconds}."""
    attend = attend or V.attend_for(views)
    N = ids_full.shape[0] - P - 1
    Tt = P + N  # total positions with KV (0 .. P+N-1)
    cos, sin = cs[0][0], cs[1][0]
    dev = ids_full.device
    scale = 1.0 / math.sqrt(f.D)
    xg = ids_full[P:P + N]
    ht = f.mm.embed_tokens(xg)
    hd = {n: ht[None].expand(G, -1, -1).contiguous() for n in views}
    ipos = torch.arange(P, P + N, device=dev)  # query positions
    jall = torch.arange(Tt, device=dev)
    groups = {}
    for n, v in views.items():
        groups.setdefault(v.group, []).append(n)
    for l, layer in enumerate(f.mm.layers):
        # ---- target (exact bf16 KV, causal)
        q, k, v = f.qkv(layer, ht)
        Kst[l][P:P + N], Vst[l][P:P + N] = k, v
        Kpre, Vx = Kst[l][:Tt].float(), Vst[l][:Tt].float()
        Kx = rp(Kpre, cos[:Tt], sin[:Tt])
        qt = rp(q.float(), cos[P:P + N], sin[P:P + N]) * scale
        lc = V.LayerCtx(f=f, l=l, P=P, N=N, Tt=Tt, G=G, Kx=Kx, Vx=Vx, Kpre=Kpre, cos=cos, sin=sin, ipos=ipos,
                        jall=jall, dev=dev, snap=snap)
        o = attend(qt, [(Kx, Vx, lc.m_le(0))])
        ht_new = f.post(layer, ht, o.to(torch.bfloat16).view(N, -1))

        # ---- drafts: G streams each
        def run_drafts(names, ctx):
            for n in names:
                vw = views[n]
                h = hd[n]  # [G, N, hid]
                lw = wsrc.draft_layer(l, layer, vw.spec)
                qs, ks, vs = f.qkv(lw, h.view(G * N, -1))
                qs = qs.view(G, N, f.H, f.D)
                ks, vs = ks.view(G, N, f.Hkv, f.D).float(), vs.view(G, N, f.Hkv, f.D).float()
                ksr = rope(ks, cos[None, P:P + N].expand(G, -1, -1), sin[None, P:P + N].expand(G, -1, -1))
                ksr, vs = vw.own_kv(lc, ks, ksr, vs)
                parts_of = vw.reference_kv(lc, ctx)
                out = torch.empty(G, N, f.H, f.D, device=dev, dtype=torch.bfloat16)
                for m in range(1, G + 1):
                    qm = rp(qs[m - 1].float(), cos[P:P + N], sin[P:P + N]) * scale
                    # in-round keys: stream m' (1..m) at query index t - m + m'
                    tix = torch.arange(N, device=dev)
                    Ke, Ve, val = [], [], []
                    for mp in range(1, m + 1):
                        tt = tix - m + mp
                        ok = tix - m + 1 >= 0  # round start >= P
                        tc = tt.clamp(min=0)
                        Ke.append(ksr[mp - 1, tc]); Ve.append(vs[mp - 1, tc]); val.append(ok)
                    extra = (torch.stack(Ke), torch.stack(Ve), torch.stack(val))
                    out[m - 1] = attend(qm, parts_of(m), extra).to(torch.bfloat16)
                hd[n] = f.post(lw, h.reshape(G * N, -1), out.view(G * N, -1)).view(G, N, -1)
                del qs, ks, vs, ksr, out, parts_of
        # ---- drafts, grouped by compressed context (computed once per group, freed after the group)
        for key, names in groups.items():
            if times is not None:
                torch.cuda.synchronize(); tg = time.time()
            ctx = V.group_context(key, lc, [views[n] for n in names])
            run_drafts(names, ctx)
            del ctx
            if times is not None:
                torch.cuda.synchronize(); times[str(key)] = times.get(str(key), 0.0) + time.time() - tg
        ht = ht_new
        del Kx, Vx, Kpre, lc
    if metrics:  # step-1 draft (stream 0) vs target, teacher-forced on ids_full; labels = next tokens
        y = ids_full[P + 1:P + 1 + N]
        mets = {}
        lts = [f.logits(ht[i:i + 256]).log_softmax(-1) for i in range(0, N, 256)]
        mets["target"] = {"nll": sum(F.nll_loss(lt, y[i * 256:i * 256 + lt.shape[0]], reduction="sum").item()
                                     for i, lt in enumerate(lts)), "n": N}
        for n, h in hd.items():
            a = {"nll": 0.0, "kl": 0.0, "tv": 0.0, "top1": 0.0, "n": N}
            for i, lt in enumerate(lts):
                ld = f.logits(h[0, i * 256:i * 256 + lt.shape[0]]).log_softmax(-1)
                yy = y[i * 256:i * 256 + lt.shape[0]]
                a["nll"] += F.nll_loss(ld, yy, reduction="sum").item()
                pt = lt.exp()
                a["kl"] += (pt * (lt - ld)).sum().item()
                a["tv"] += 0.5 * (pt - ld.exp()).abs().sum().item()
                a["top1"] += (lt.argmax(-1) == ld.argmax(-1)).sum().item()
            mets[n] = a
        del lts
        return mets
    tgt = torch.cat([f.logits(ht[i:i + 512]).argmax(-1) for i in range(0, N, 512)])
    preds = {}
    for n, h in hd.items():
        hf = h.reshape(G * N, -1)
        preds[n] = torch.cat([f.logits(hf[i:i + 512]).argmax(-1) for i in range(0, G * N, 512)]).view(G, N)
    return tgt, preds
