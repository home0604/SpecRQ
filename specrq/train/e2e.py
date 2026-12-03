"""End-to-end (output-distribution) fine-tune of 'p'-format KV draft codebooks (rqd_e2e train / eval).

Draft = the target's weights reading a VQ-coded KV: a query-only forward where each sampled query position i reads, at
every layer, the target's exact pre-RoPE context KV j <= i - 1 (exact for j < SINKS and j > i - R, coded by
finetune.Q otherwise, STE through the assignment) plus its own K / V at i. Teacher = the same forward with all context
exact (== the target's next-token distribution). Trainable: the codebooks of the read stages + mu / sd (weights frozen;
with --bmu N only the codebook and sd, global mu frozen).
Objectives (dist_metrics, mean over positions):
  kl    forward KL(p_target || p_draft)                       (e2enkl / h4o3 = O3)
  tv    total variation 0.5 |p_t - p_d|_1 (= 1 - sampling acceptance)   (h4o4 = O4, the current main codebook)
  ce    CE(target top-1) + beta * relu(delta - margin)         (h4o5 = O5)
  klce  kl + beta * (ce + relu(delta - margin))
  nested (--nest W, level 2): W * loss(stage 1) + loss(stages 1+2); --nest_norm / --nest_lag as in finetune.
Per step: a training sequence (every --inner steps, from gen = Generator(seed)), RoPE offset ~ U[0, max_pos - T), --nq
query positions (data.sample_qpos), in this RNG order; Adam(lr) with 5 % linear warm-up and cosine decay, grad clip;
the held-out batch (Generator(123), fixed offset eval_off) every eval_every steps picks the best checkpoint (sel_key).
Outputs: <paths.cb_dir>/<out_prefix><tag>{,_last}.{pt,json} and <tag>.jsonl.
Moved from experiments/26_magicvq/rqd_e2e.py (prefill_kv ... evaluate), restructure step 2d; the model wrapper is
specrq.tau.model.M and the prefill specrq.tau.gen.prefill_and_generate (no SnapKV selection), as tau_eval's were.
rqd_e2e.py keeps the CLI and the data prep (prep mode) and re-exports these names.
"""
import functools
import json
import math
import time

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from specrq import paths as SP
from specrq.tau import gen as TG
from specrq.tau import model as TM

from .data import MODEL, SINKS, rope, sample_qpos
from .finetune import CBDIR, Q

DATA = SP.get("rqd_seqs")


# ------------------------------------------------------------------------------------------------ model pieces
@torch.no_grad()
def prefill_kv(f, ids, Kst, Vst):
    """exact bf16 prefill (SDPA causal, as rqd_collect / tau_eval); fills Kst / Vst[l][:T] with pre-RoPE K, V."""
    TG.prefill_and_generate(f, ids, 0, Kst, Vst, PF_CS)


PF_CS = None


def qattn(qr, qpos, K, V, Kh, Vh, ks, vs, R, chunk=128):
    """query-only attention. qr [n, H, D] fp32 (post-RoPE, scaled), qpos [n] (offset-free), K / V [Tc, Hkv, D] exact
    context (post-RoPE K), Kh / Vh VQ-coded context or None (teacher: all exact), ks / vs [n, Hkv, D] the query's own
    K (post-RoPE) / V. Context j <= i - 1: exact for j < SINKS or j > i - R, VQ otherwise; own key at i exact."""
    n, H, D = qr.shape
    Hkv = K.shape[1]
    G = H // Hkv
    Tc = K.shape[0]
    jj = torch.arange(Tc, device=qr.device)
    Kt, Vt = K.permute(1, 2, 0), V.permute(1, 0, 2)
    if Kh is not None:
        Kht, Vht = Kh.permute(1, 2, 0), Vh.permute(1, 0, 2)
    outs = []
    for i0 in range(0, n, chunk):
        qq = qr[i0:i0 + chunk]
        m = qq.shape[0]
        ip = qpos[i0:i0 + chunk]
        qg = qq.view(m, Hkv, G, D).permute(1, 2, 0, 3).reshape(Hkv, G * m, D)
        causal = jj[None, :] <= ip[:, None] - 1  # [m, Tc]
        s = torch.bmm(qg, Kt).view(Hkv, G, m, Tc)
        if Kh is not None:
            exact = (jj[None, :] < SINKS) | (jj[None, :] > ip[:, None] - max(R, 1))
            s = torch.where(exact, s, torch.bmm(qg, Kht).view(Hkv, G, m, Tc))
        s = s.masked_fill(~causal, float("-inf"))
        kself = ks[i0:i0 + chunk].permute(1, 0, 2)  # [Hkv, m, D]
        sself = (qg.view(Hkv, G, m, D) * kself[:, None]).sum(-1, keepdim=True)  # [Hkv, G, m, 1]
        p = torch.cat([s, sself], -1).softmax(-1)
        pc, ps = p[..., :Tc], p[..., Tc:]
        if Kh is not None:
            o = (torch.bmm((pc * exact).view(Hkv, G * m, Tc), Vt) + torch.bmm((pc * ~exact).view(Hkv, G * m, Tc), Vht))
        else:
            o = torch.bmm(pc.reshape(Hkv, G * m, Tc), Vt)
        o = o.view(Hkv, G, m, D) + ps * vs[i0:i0 + chunk].permute(1, 0, 2)[:, None]
        outs.append(o.permute(2, 0, 1, 3).reshape(m, H, D))
    return torch.cat(outs)


class Ctx:
    """per-step context: exact pre-RoPE K / V of all layers (bf16, [T, Hkv, D]), query positions, RoPE offset."""

    def __init__(self, Kst, Vst, qpos, off, cos, sin):
        self.Kst, self.Vst, self.qpos, self.off, self.cos, self.sin = Kst, Vst, qpos, off, cos, sin
        self.Tc = int(qpos.max())  # context keys j <= max(qpos) - 1

    def kv(self, l):
        pos = torch.arange(self.Tc, device="cuda") + self.off
        return rope(self.Kst[l][:self.Tc].float(), self.cos[pos], self.sin[pos]), self.Vst[l][:self.Tc].float()


def layer_fn(f, l, h, ctx, qs, lv, R):
    """one decoder layer of the query-only forward. qs: [Q_K, Q_V] of layer l (None: teacher), lv: stages read."""
    layer = f.mm.layers[l]
    n = h.shape[0]
    q, k, v = f.qkv(layer, h)
    pq = ctx.qpos + ctx.off
    qr = rope(q.float(), ctx.cos[pq], ctx.sin[pq]) / math.sqrt(f.D)
    kr = rope(k.float(), ctx.cos[pq], ctx.sin[pq])
    K, V = ctx.kv(l)
    Kh = Vh = None
    if qs is not None:
        Kh = qs[0](K, all_levels=True)[lv - 1]
        Vh = qs[1](V, all_levels=True)[lv - 1]
        Kh = torch.cat([K[:SINKS], Kh[SINKS:]])
        Vh = torch.cat([V[:SINKS], Vh[SINKS:]])
    o = qattn(qr, ctx.qpos, K, V, Kh, Vh, kr, v.float(), R)
    return f.post(layer, h, o.to(torch.bfloat16).reshape(n, -1))


def qforward(f, ids_q, ctx, qsets, lv, R, ckpt):
    """ids_q [n] (token at each query position) -> logits [n, V] fp32. qsets: per layer [Q_K, Q_V] or None."""
    h = f.mm.embed_tokens(ids_q)
    for l in range(f.nl):
        fn = functools.partial(layer_fn, f, l, ctx=ctx, qs=None if qsets is None else qsets[l], lv=lv, R=R)
        h = checkpoint(fn, h, use_reentrant=False) if ckpt else fn(h)
    return f.logits(h)


def dist_metrics(zt, zd, a, grad=True):
    """per-position losses. zt teacher logits (no grad), zd draft logits. Returns (loss, dict of means)."""
    lt = zt.log_softmax(-1)
    ld = zd.log_softmax(-1)
    pt = lt.exp()
    y = zt.argmax(-1)
    kl = (pt * (lt - ld)).sum(-1)
    tv = 0.5 * (pt - ld.exp()).abs().sum(-1)
    ce = -ld.gather(1, y[:, None])[:, 0]
    ldo = ld.scatter(1, y[:, None], float("-inf"))
    margin = -ce - ldo.amax(-1)
    top1 = (zd.argmax(-1) == y).float()
    if a.loss == "kl":
        loss = kl.mean()
    elif a.loss == "ce":
        loss = (ce + a.beta * F.relu(a.delta - margin)).mean()
    elif a.loss == "tv":
        loss = tv.mean()
    elif a.loss == "klce":
        loss = kl.mean() + a.beta * (ce + F.relu(a.delta - margin)).mean()
    m = {"kl": kl.mean().item(), "tv": tv.mean().item(), "top1": top1.mean().item(), "ce": ce.mean().item(),
         "margin_neg": (margin < 0).float().mean().item()}
    if getattr(a, "bmu", 0):  # E11 H4: mean draft margin of the target's top-1
        m["margin_mean"] = margin.mean().item()
    return loss, m


# ------------------------------------------------------------------------------------------------ train / eval
def load_cb_qsets(path, level, train=False, freeze_s1=False, no_stats=False, bmu=0):
    st = torch.load(path, weights_only=False)
    qsets = [[Q(st["cb"][l][kv], st["mu"][l][kv], st["sd"][l][kv], level, train and not (no_stats or freeze_s1),
                freeze_s1 and train, bmu) for kv in range(2)] for l in range(32)]
    if not train:
        for qq in qsets:
            for x in qq:
                for p in x.params():
                    p.requires_grad_(False)
    return st, qsets


class Runner:
    def __init__(self, a):
        from transformers import AutoModelForCausalLM
        global PF_CS
        self.a = a
        model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.bfloat16, local_files_only=True).cuda().eval()
        for p in model.parameters():
            p.requires_grad_(False)
        self.f = TM.M(model)
        self.data = torch.load(f"{DATA}/seqs_T{a.T}.pt")
        npos = max(40000, getattr(a, "max_pos", 0), a.eval_off + a.T + 512)  # E11 H4: up to max_pos (default 40000)
        cs = self.f.cos_sin(torch.arange(npos, device="cuda"))
        PF_CS = cs
        self.cos, self.sin = cs[0][0], cs[1][0]
        maxT = max(len(s["ids"]) for s in self.data["train"] + self.data["heldout"]) + 8
        self.Kst = [torch.empty(maxT, self.f.Hkv, self.f.D, device="cuda", dtype=torch.bfloat16) for _ in range(self.f.nl)]
        self.Vst = [torch.empty(maxT, self.f.Hkv, self.f.D, device="cuda", dtype=torch.bfloat16) for _ in range(self.f.nl)]
        self.cur = None
        # fixed held-out batch: positions per sequence (seeded), offset a.eval_off
        g = torch.Generator().manual_seed(123)
        self.ho = [(i, sample_qpos(s, a.nq_eval, g)) for i, s in enumerate(self.data["heldout"])]

    def load_seq(self, seq):
        if self.cur != seq["name"]:
            prefill_kv(self.f, torch.tensor(seq["ids"], device="cuda"), self.Kst, self.Vst)
            self.cur = seq["name"]

    def batch(self, seq, qpos, off):
        self.load_seq(seq)
        qpos = qpos.cuda()
        ids = torch.tensor(seq["ids"], device="cuda")[qpos]
        return ids, Ctx(self.Kst, self.Vst, qpos, off, self.cos, self.sin)

    @torch.no_grad()
    def teacher(self, ids, ctx):
        return qforward(self.f, ids, ctx, None, 0, self.a.R, False)

    @torch.no_grad()
    def heldout(self, qsets, levels):
        """held-out metrics (means over all held-out positions) of qsets at each level in `levels`."""
        a = self.a
        acc = {lv: {} for lv in levels}
        ntot = 0
        for i, qpos in self.ho:
            ids, ctx = self.batch(self.data["heldout"][i], qpos, a.eval_off)
            zt = self.teacher(ids, ctx)
            n = ids.shape[0]
            ntot += n
            for lv in levels:
                zd = qforward(self.f, ids, ctx, qsets, lv, a.R, False)
                _, m = dist_metrics(zt, zd, a)
                for k_, v_ in m.items():
                    acc[lv][k_] = acc[lv].get(k_, 0.0) + v_ * n
        return {f"L{lv}": {k_: v_ / ntot for k_, v_ in acc[lv].items()} for lv in levels}


def train(a):
    torch.backends.cuda.matmul.allow_tf32 = a.tf32
    r = Runner(a)
    f = r.f
    t0 = time.time()
    st, qsets = load_cb_qsets(a.init, a.level, True, a.freeze_s1, a.no_stats, a.bmu)
    params = [p for qq in qsets for x in qq for p in x.params()]
    print("init", a.init, "trainable tensors", len(params), "elems", sum(p.numel() for p in params), flush=True)
    ref_q = load_cb_qsets(a.lag_ref, 1)[1] if a.nest_lag is not None else None
    levels = [1, 2] if a.level == 2 else [1]
    log_path = f"{CBDIR}/{a.out_prefix}{a.tag}.jsonl"
    logf = open(log_path, "w")

    def log(rec):
        print(json.dumps(rec), flush=True)
        logf.write(json.dumps(rec) + "\n"); logf.flush()

    if a.check:  # sanity: draft with exact context == teacher; teacher top-1 vs the full SDPA prefill
        seq = r.data["heldout"][0]
        g = torch.Generator().manual_seed(5)
        ids, ctx = r.batch(seq, sample_qpos(seq, 128, g), a.eval_off)
        zt = r.teacher(ids, ctx)
        ident = [[lambda x, all_levels=True: [x, x], lambda x, all_levels=True: [x, x]] for _ in range(32)]
        with torch.no_grad():
            zd = qforward(f, ids, ctx, ident, 2, a.R, False)
            ctx0 = Ctx(r.Kst, r.Vst, ctx.qpos, 0, r.cos, r.sin)
            zt0 = r.teacher(ids, ctx0)
        _, m = dist_metrics(zt, zd, a)
        _, m0 = dist_metrics(zt, zt0, a)
        # full-sequence bf16 forward argmax (independent path) at the query positions
        full = torch.tensor(seq["ids"], device="cuda")
        with torch.no_grad():
            hs = f.mm(full[None]).last_hidden_state[0]
            out = f.m.lm_head(hs[ctx.qpos]).float()
        top_full = (out.argmax(-1) == zt.argmax(-1)).float().mean().item()
        log({"check": {"exact_vq_vs_teacher": m, "offset0_vs_offset": m0, "teacher_top1_vs_hf_forward": top_full}})
        del out, hs

    hist = []
    h0 = r.heldout(qsets, levels)
    log({"step": 0, "heldout": h0, "s": round(time.time() - t0, 1)})
    hist.append({"step": 0, "heldout": h0})
    ref = {1: 1.0, 2: 1.0}
    if a.nest is not None and a.nest_norm:
        k_ = a.loss if a.loss in ("kl", "tv", "ce") else "kl"
        ref = {1: h0["L1"][k_], 2: h0["L2"][k_]}
    opt = torch.optim.Adam(params, lr=a.lr)
    warm = max(1, a.steps // 20)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda it: min(1.0, (it + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(it, a.steps) / a.steps)))
    gen = torch.Generator().manual_seed(a.seed)
    W = a.nest if a.nest is not None else 0.0
    rbar = None
    best = (float("inf"), None)
    key = "kl" if a.loss not in ("ce",) else "ce"
    if a.sel_key:  # E11 H4: e.g. tv for --loss tv
        key = a.sel_key
    tr = r.data["train"]
    seq = None
    for it in range(a.steps):
        if it % a.inner == 0:
            seq = tr[int(torch.randint(0, len(tr), (1,), generator=gen))]
        T = len(seq["ids"])
        off = int(torch.randint(0, max(1, a.max_pos - T), (1,), generator=gen))
        qpos = sample_qpos(seq, a.nq, gen)
        ids, ctx = r.batch(seq, qpos, off)
        zt = r.teacher(ids, ctx)
        rec = {"step": it + 1, "seq": seq["name"]}
        if a.nest is None:
            zd = qforward(f, ids, ctx, qsets, a.level, a.R, True)
            loss, m = dist_metrics(zt, zd, a)
            rec.update({f"L{a.level}": m})
        else:
            zd1 = qforward(f, ids, ctx, qsets, 1, a.R, True)
            l1, m1 = dist_metrics(zt, zd1, a)
            if W > 0:
                (W * l1 / ref[1]).backward()
            del zd1
            zd2 = qforward(f, ids, ctx, qsets, 2, a.R, True)
            l2, m2 = dist_metrics(zt, zd2, a)
            loss = l2 / ref[2]
            rec.update({"L1": m1, "L2": m2, "W": W})
            if ref_q is not None:
                with torch.no_grad():
                    zr = qforward(f, ids, ctx, ref_q, 1, a.R, False)
                    lr_, mr = dist_metrics(zt, zr, a)
                rr = l1.item() / max(lr_.item(), 1e-8)
                rbar = rr if rbar is None else 0.9 * rbar + 0.1 * rr
                W = max(0.0, W + a.lag_eta * (rbar - 1 - a.nest_lag))
                rec.update({"Lref": mr, "rbar": rbar})
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(params, a.clip) if a.clip > 0 else torch.zeros(())
        opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
        rec.update({"loss": loss.item(), "gnorm": gn.item(), "lr": sched.get_last_lr()[0], "s": round(time.time() - t0, 1),
                    "peak_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2)})
        if it % a.log_every == 0:
            log(rec)
        hist.append(rec)
        if (it + 1) % a.eval_every == 0 or it + 1 == a.steps:
            ho = r.heldout(qsets, levels)
            log({"step": it + 1, "heldout": ho, "s": round(time.time() - t0, 1)})
            hist.append({"step": it + 1, "heldout": ho})
            sel = ho[f"L{a.level}"][key] if a.nest is None else (W * ho["L1"][key] / ref[1] + ho["L2"][key] / ref[2])
            if a.nest is not None and a.nest_lag is not None:
                sel = ho["L2"][key]
            if sel < best[0]:
                best = (sel, it + 1)
                save_cb(a, st, qsets, hist, best, "")
    save_cb(a, st, qsets, hist, best, "_last")
    print("done best", best, f"{time.time() - t0:.0f}s", flush=True)


def save_cb(a, st, qsets, hist, best, suffix):
    out = {k: v for k, v in st.items()}
    cb, mu, sd = [], [], []
    for l in range(32):
        ex = [qsets[l][kv].export() for kv in range(2)]
        cb.append([ex[kv][0] for kv in range(2)])
        mu.append([ex[kv][1] for kv in range(2)])
        sd.append([ex[kv][2] for kv in range(2)])
    out.update({"cb": cb, "mu": mu, "sd": sd,
                "trained": {"tag": a.tag, "kind": "e2e", "level": a.level, "R": a.R, "loss": a.loss, "args": vars(a),
                            "best_step": best[1], "init": a.init}})
    torch.save(out, f"{CBDIR}/{a.out_prefix}{a.tag}{suffix}.pt")
    json.dump({"args": vars(a), "best": best, "hist": hist},
              open(f"{CBDIR}/{a.out_prefix}{a.tag}{suffix}.json", "w"), indent=1)


def evaluate(a):
    torch.backends.cuda.matmul.allow_tf32 = False
    r = Runner(a)
    res = {}
    for t, p in (x.split("=", 1) for x in a.eval_cb):
        lv = a.eval_level or 2
        _, qsets = load_cb_qsets(p, lv, bmu=a.bmu)
        res[t] = r.heldout(qsets, [1, 2] if a.eval_level is None else [lv])
        print(t, json.dumps(res[t]), flush=True)
    json.dump({"args": vars(a), "res": res}, open(f"{CBDIR}/rqd_e2e_eval_{a.tag}.json", "w"), indent=1)
