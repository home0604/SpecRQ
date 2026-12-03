"""Gradient fine-tune of 'p'-format KV codebooks, layer-local (rqd_train): the trainable quantizer Q and the per-layer loop.

Q: one (layer, K / V) quantizer. Code (x - mu) / sd (or, with bmu = N, (x - m_b) / sd with the N-token block mean, global
mu frozen) stage by stage with the nearest codeword (assignment recomputed every step, not differentiated); the gradient
reaches the selected codewords and mu / sd (straight-through w.r.t. the assignment). Trainable: the codebooks of the
stages read by `level` (stage 1 frozen with freeze_s1) and, unless no_stats, mu / sd (log-sd).
Objectives of run_layer (data: the rqd_collect dumps, specrq.train.data; held-out sequences decide whether a layer
keeps its trained parameters):
  --loss attn  quality.attn_err ratio: attention-output error after o_proj, exact sinks + recent window R, RoPE offset
               ~ U[0, max_pos - T) per step (the default; h4o2 = O2)
  --loss mse   quality.mse_err: relative K / V reconstruction error in the original post-RoPE space (h4o1 = O1)
  --nest W     W * attn(stage 1) + attn(stages 1+2) (nested prefix; --nest_norm: each term over its initial held-out
               value; --nest_lag EPS: min L2 s.t. L1 <= (1 + EPS) L1_ref, W a Lagrange multiplier)
Seeds: per layer gen = Generator(1000 + l): per step the training sequence, the RoPE offset and the query subset (in this
order). Adam(lr), cosine schedule over `steps`.
Moved unchanged from experiments/26_magicvq/rqd_train.py (Q, run_layer, eval_layer, merge), restructure step 2d;
rqd_train.py keeps the CLI and re-exports these names.
"""
import json
import math
import os
import time

import torch

from specrq import paths as SP

from .data import ACTS, D, HKV, MODEL, SINKS, block_mean_seq, load_wo, rope  # noqa: F401
from .quality import attn_err, mse_err

TRAIN = SP.get("acts_train")
CBDIR = SP.get("cb_dir")
BASE = f"{CBDIR}/cb_d8K256x2_post_cn_greedy.pt"


class Q:
    """trainable 'p'-format quantizer of one (layer, K/V)."""

    def __init__(self, cbs, mu, sd, level, train_stats=True, freeze_s1=False, bmu=0):
        self.level = level
        self.d = cbs[0].shape[-1]  # sub-vector dim from the codebook (8 for the cb_d8* files)
        self.bmu = bmu  # E11 H4: block-mean block (0 = global mu, the default)
        self.cb = [torch.nn.Parameter(c.cuda().float().clone()) if s < level and not (freeze_s1 and s == 0)
                   else c.cuda().float() for s, c in enumerate(cbs)]
        self.mu0, self.sd0 = mu.cuda().float(), sd.cuda().float()
        self.dmu = torch.nn.Parameter(torch.zeros_like(self.mu0))
        self.lsd = torch.nn.Parameter(torch.zeros_like(self.sd0))
        self.train_stats = train_stats

    def params(self):
        if self.bmu:  # global mu cancels under the block mean: frozen; only the sd is trained
            return [c for c in self.cb[:self.level] if isinstance(c, torch.nn.Parameter)] + ([self.lsd] if self.train_stats else [])
        return [c for c in self.cb[:self.level] if isinstance(c, torch.nn.Parameter)] + ([self.dmu, self.lsd] if self.train_stats else [])

    def stats(self):
        return self.mu0 + self.sd0 * self.dmu, self.sd0 * self.lsd.exp()

    def __call__(self, x, all_levels=False):
        """x [T, Hkv, D] fp32 (post-RoPE K or V) -> recon at `level` (differentiable wrt codewords, mu, sd);
        all_levels: list of the recons after stage 1 .. level (nested prefixes)."""
        T = x.shape[0]
        d = self.d
        mu, sd = self.stats()
        if self.bmu:  # bmu_tau.BlockMuQuant semantics: code (x - m_b) / sd, decode y * sd + m_b (mu cancels)
            mu = block_mean_seq(x.detach(), self.bmu)
        xs = ((x - mu) / sd).permute(1, 0, 2).reshape(HKV, T * (D // d), d)  # [H, N, d]
        r = xs.detach().clone()
        acc = 0
        outs = []
        for s in range(self.level):
            cb = self.cb[s]
            with torch.no_grad():
                cn = (cb * cb).sum(-1)
                c = torch.empty(r.shape[:2], dtype=torch.long, device=r.device)
                ch = int(os.environ.get("MV_Q_CHUNK", 1 << 17))  # E11: smaller chunks for large K (default unchanged)
                for i in range(0, r.shape[1], ch):
                    c[:, i:i + ch] = (cn[:, None] - 2 * torch.bmm(r[:, i:i + ch], cb.detach().transpose(1, 2))).argmin(-1)
            sel = torch.gather(cb, 1, c[..., None].expand(-1, -1, d))
            acc = acc + sel
            r = r - sel.detach()
            if all_levels:
                outs.append(acc.reshape(HKV, T, D).permute(1, 0, 2) * sd + mu)
        if all_levels:
            return outs
        y = acc.reshape(HKV, T, D).permute(1, 0, 2)
        return y * sd + mu

    def export(self):
        mu, sd = self.stats()
        return [c.detach().float().cpu() for c in self.cb], mu.detach().cpu(), sd.detach().cpu()




def run_layer(l, a, meta, base, cos, sin, log, lag_ref=None):
    Wo = load_wo(l).cuda().float()
    data = []
    for s in meta["seqs"]:
        x = torch.load(f"{ACTS}/s{s['idx']}_L{l}.pt")
        data.append({k: v.cuda() for k, v in x.items()})
    ho = set(a.heldout)
    tr = [i for i in range(len(data)) if i not in ho]
    qs = [Q(base["cb"][l][kv], base["mu"][l][kv], base["sd"][l][kv], a.level, not (a.no_stats or a.freeze_s1),
            a.freeze_s1, a.bmu) for kv in range(2)]
    params = qs[0].params() + qs[1].params()
    opt = torch.optim.Adam(params, lr=a.lr)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda it: 0.5 * (1 + math.cos(math.pi * min(it, a.steps) / a.steps)))
    gen = torch.Generator().manual_seed(1000 + l)
    scale = 1 / math.sqrt(D)

    def loss_on(i, off, qsel=None, grad=True):
        x = data[i]
        T = x["K"].shape[0]
        pos = torch.arange(T, device="cuda") + off
        K = rope(x["K"].float(), cos[pos], sin[pos])
        V = x["V"].float()
        qp = x["qpos"] if qsel is None else x["qpos"][qsel]
        qq = x["Q"].float() if qsel is None else x["Q"][qsel].float()
        q = rope(qq, cos[qp + off], sin[qp + off]) * scale
        with torch.set_grad_enabled(grad):
            if a.nest is not None:  # v8: nested prefix loss  w * attn(stage 1) + attn(stages 1+2)  (same den)
                Ks, Vs = qs[0](K, True), qs[1](V, True)
                tot = 0.0
                terms.clear()
                for s_, (Kh, Vh) in enumerate(zip(Ks, Vs)):
                    Kh = torch.cat([K[:SINKS], Kh[SINKS:]])
                    Vh = torch.cat([V[:SINKS], Vh[SINKS:]])
                    n_, d_ = attn_err(q, qp, K, V, Kh, Vh, a.R, Wo)
                    terms.append(n_.detach())
                    tot = tot + (wl[0] if s_ == 0 else 1.0) * n_ / ref[s_]  # v9 --nest_norm: ref = init held-out
                if qref is not None:  # v9 --nest_lag: stage-1 loss of the reference (t1w) codebook on the same batch
                    with torch.no_grad():
                        Kr, Vr = qref[0](K), qref[1](V)
                        Kr = torch.cat([K[:SINKS], Kr[SINKS:]])
                        Vr = torch.cat([V[:SINKS], Vr[SINKS:]])
                        terms.append(attn_err(q, qp, K, V, Kr, Vr, a.R, Wo)[0])
                return tot, d_
            Kh, Vh = qs[0](K), qs[1](V)
            Kh = torch.cat([K[:SINKS], Kh[SINKS:]])
            Vh = torch.cat([V[:SINKS], Vh[SINKS:]])
            if a.loss == "mse":  # (loss, 1): held-out = mean over held-out sequences of the per-sequence relative error
                return mse_err(x["qpos"], K, V, Kh, Vh, a.R)[0], torch.ones((), device="cuda")
            return attn_err(q, qp, K, V, Kh, Vh, a.R, Wo)

    terms = []  # nested: per-level numerators of the last loss_on call (stage 1, stages 1+2[, reference stage 1])
    wl = [a.nest]  # nested: current stage-1 weight (fixed, or the Lagrange multiplier under --nest_lag)
    qref = None
    if a.nest_lag is not None:  # v9: min L2 s.t. L1 <= L1_ref (1 + eps); W <- max(0, W + eta (EMA(L1 / L1_ref) - 1 - eps))
        qref = [Q(lag_ref["cb"][l][kv], lag_ref["mu"][l][kv], lag_ref["sd"][l][kv], 1, False) for kv in range(2)]
        rbar = None
    ref = [1.0, 1.0]  # nested: per-term normalisers (raw objective: 1)
    split = {}

    def heldout(key=None):
        torch.backends.cuda.matmul.allow_tf32 = False
        num = den = 0.0
        tn = [0.0, 0.0, 0.0]
        with torch.no_grad():
            for i in sorted(ho):
                n_, d_ = loss_on(i, a.eval_off, grad=False)
                num += n_.item(); den += d_.item()
                for k_, t_ in enumerate(terms):
                    tn[k_] += t_.item()
        torch.backends.cuda.matmul.allow_tf32 = a.tf32
        if key and a.nest is not None:  # v9: separate held-out L1 / L2 attention loss
            split[key] = [tn[0] / den, tn[1] / den] + ([tn[2] / den] if qref is not None else [])
        return num / den

    t0 = time.time()
    init = [p.detach().clone() for p in params]
    before = heldout("before")
    if a.nest is not None and a.nest_norm:  # v9: W * L1 / L1_init + L2 / L2_init (W = relative priority)
        ref[0], ref[1] = split["before"]
        before = a.nest + 1.0
    hist = []
    for it in range(a.steps):
        i = tr[int(torch.randint(0, len(tr), (1,), generator=gen))]
        T = data[i]["K"].shape[0]
        off = int(torch.randint(0, max(1, a.max_pos - T), (1,), generator=gen))
        nq = data[i]["qpos"].numel()
        qsel = torch.randperm(nq, generator=gen)[:a.nq_step].cuda()
        num, den = loss_on(i, off, qsel)
        loss = num / den
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step(); sched.step()
        if qref is not None:
            r_ = (terms[0] / terms[2]).item()
            rbar = r_ if rbar is None else 0.9 * rbar + 0.1 * r_
            wl[0] = max(0.0, wl[0] + a.lag_eta * (rbar - 1 - a.nest_lag))
        if it % 50 == 0 or it == a.steps - 1:
            hist.append((it, round(loss.item(), 5)) + ((round(wl[0], 4), round(rbar, 4)) if qref is not None else ()))
    after = heldout("after")
    keep = after < before
    if qref is not None:  # lag: keep unless held-out L2 got > 1 % worse, or L1 got worse without an L2 gain
        (b1, b2), (a1, a2) = split["before"][:2], split["after"][:2]
        keep = (a2 <= 1.01 * b2 and a1 < b1) or (a2 < b2 and a1 <= b1)
    if not keep:
        with torch.no_grad():
            for p, p0 in zip(params, init):
                p.copy_(p0)
    out = [qq.export() for qq in qs]
    rec = {"layer": l, "heldout_before": before, "heldout_after": after, "kept": keep, "hist": hist, "W_final": wl[0],
           **({"heldout_L1L2_before": split["before"], "heldout_L1L2_after": split["after"]} if split else {}),
           "s": time.time() - t0}
    log(rec)
    torch.save({"layer": l, "kv": out, "rec": rec}, f"{TRAIN}/{a.tag}/L{l}.pt")
    del data
    torch.cuda.empty_cache()
    return rec


@torch.no_grad()
def eval_layer(l, a, meta, cbs, cos, sin):
    """held-out attention-output loss (pooled ratio, as run_layer's held-out) and K / V relative MSE for each codebook."""
    torch.backends.cuda.matmul.allow_tf32 = False
    Wo = load_wo(l).cuda().float()
    out = {}
    data = {i: {k: v.cuda() for k, v in torch.load(f"{ACTS}/s{meta['seqs'][i]['idx']}_L{l}.pt").items()} for i in a.heldout}
    for tag, st in cbs.items():
        qs = [Q(st["cb"][l][kv], st["mu"][l][kv], st["sd"][l][kv], a.level, False, bmu=a.bmu) for kv in range(2)]
        num = den = 0.0
        eks, evs = [], []
        for i, x in data.items():
            T = x["K"].shape[0]
            pos = torch.arange(T, device="cuda") + a.eval_off
            K = rope(x["K"].float(), cos[pos], sin[pos])
            V = x["V"].float()
            q = rope(x["Q"].float(), cos[x["qpos"] + a.eval_off], sin[x["qpos"] + a.eval_off]) / math.sqrt(D)
            Kh, Vh = qs[0](K), qs[1](V)
            Kh = torch.cat([K[:SINKS], Kh[SINKS:]])
            Vh = torch.cat([V[:SINKS], Vh[SINKS:]])
            n_, d_ = attn_err(q, x["qpos"], K, V, Kh, Vh, a.R, Wo)
            num += n_.item(); den += d_.item()
            _, ek, ev = mse_err(x["qpos"], K, V, Kh, Vh, a.R)
            eks.append(ek.item()); evs.append(ev.item())
        out[tag] = {"attn": num / den, "mseK": sum(eks) / len(eks), "mseV": sum(evs) / len(evs)}
    print(l, json.dumps(out), flush=True)
    return out


def merge(a):
    base = torch.load(a.init if a.bmu else BASE, weights_only=False)
    st = {k: v for k, v in base.items()}
    cb, mu, sd, recs = [], [], [], []
    for l in range(32):
        x = torch.load(f"{TRAIN}/{a.tag}/L{l}.pt")
        cb.append([x["kv"][kv][0] for kv in range(2)])
        mu.append([x["kv"][kv][1] for kv in range(2)])
        sd.append([x["kv"][kv][2] for kv in range(2)])
        recs.append(x["rec"])
    st.update({"cb": cb, "mu": mu, "sd": sd, "trained": {"tag": a.tag, "level": a.level, "R": a.R, "loss": a.loss,
                                                          "args": vars(a),
                                                          "per_layer": recs}})
    if a.nest is not None:
        st["trained"]["nest"] = a.nest
    if a.init or a.freeze_s1:
        st["trained"].update(init=a.init, freeze_s1=a.freeze_s1)
    torch.save(st, f"{CBDIR}/{a.out_prefix}{a.tag}.pt")
    json.dump({"args": vars(a), "per_layer": recs,
               "mean_before": sum(r["heldout_before"] for r in recs) / 32,
               "mean_after": sum(r["heldout_after"] if r["kept"] else r["heldout_before"] for r in recs) / 32,
               "train_s": sum(r["s"] for r in recs)},
              open(f"{CBDIR}/{a.out_prefix}{a.tag}.json", "w"), indent=1)
    print("merged", a.tag, sum(r["kept"] for r in recs), "layers kept",
          round(sum(r["heldout_before"] for r in recs) / 32, 4), "->",
          round(sum(r["heldout_after"] if r["kept"] else r["heldout_before"] for r in recs) / 32, 4))
