"""specrq.eval fast: modeled throughput rows (tiers composed / predicted) for a composition mode.

uniform      one template for all 32 layers; measured tau of the draft; kernel us from a KERNEL_RULE (model.py; default
             'all'). With --kernel latest it reproduces experiments/53_template_select/speedup_ar.py for the same drafts /
             cells / B (--compare). --snap_fi: SnapKV step with the FlashInfer best attention (tier predicted, [I]);
             (ctx, B) without an FI measurement -> status 'snap_fi missing for (ctx, B)' (speedup_ar refuses too).
independent  per-layer template list; t_step = REST + WIN + sum_l kernel us(template_l) / 1000; tau predicted from the
             per-layer attention errors of a quality json (mean over the 32 layers, as the tau_pred curve was built) by a
             per-cell, per-gamma ceil fit  g + 1 - tau = A * attn^b  over the uniform k-means templates (tier predicted).
             The fit x range, in-sample residuals and an 'extrapolated' flag are recorded per (cell, gamma); the predicted
             tau is made non-decreasing in gamma (cumulative max; raw values in prov.tau_raw).
joint        not supported (exit 2).
A missing kernel cost marks the row 'kernel missing' unless --whatif_us is given (then tier predicted, flagged in prov).
Kernel / step lookups only use measured keys that match the draft's template, block size N, stages L and recent window R
(sources.kernel_issue / step_issue); otherwise 'kernel missing' / 'step constants missing'.
t_enc: --tenc cfg (configs/defaults.toml model.tenc, stale, see TENC_NOTE) or measured (CUDA-encoder e2e median per (ctx, B);
'tenc measured missing' elsewhere). HBM: e2e allocation with P = cell ctx and gen = --gen (default 256).
"""
import json
import math
import os

import numpy as np

from . import model as M
from . import schema as SC
from . import sources as SRC

SNAP = "snapkv4096@w4"
DEFAULT_DRAFTS = [SNAP, "vqpkm_p12b128kvL1+r128@w4", "vqph4o4b128kvL1+r128@w4", "vqppc_p12r3_cf1b128kvL1+r128@w4"]
LABELS = {SNAP: "SnapKV-4096", "vqpkm_p12b128kvL1+r128@w4": "VQ d4 K256 k-means",
          "vqph4o4b128kvL1+r128@w4": "VQ d4 K256 trained (O4)",
          "vqppc_p12r3_cf1b128kvL1+r128@w4": "VQ d4 K256 closed-form (cf3)"}
GRID_SRC = "results/E11/batch_grid/batch_grid.json"
CURVE = M.RR("E11", "tau_pred", "curve.json")
QUALITY_DEFAULT = [M.RR("E11", "cb_axes", "axes32.json"), M.RR("E10", "vq_cbspace", "quality_km32.json")]


def label(key):
    return LABELS.get(key, key.replace("@w4", ""))


def resolve_cells(spec, scb_json=None):
    """'speedup_ar' (default set, its order) | 'e44km' | comma list of cell ids -> [(group, label, ctx, drafts, id)]"""
    out = []
    for s in spec.split(","):
        s = s.strip()
        if s == "speedup_ar":
            out += SRC.speedup_ar_cells(scb_json)
        elif s == "e44km":
            out += [SRC.load_cell(c) + (c,) for c in SRC.e44km_cell_ids()]
        elif s:
            out.append(SRC.load_cell(s) + (s,))
    return out


def _row(**kw):
    base = dict(draft=None, label=None, kind=None, mode="uniform", cell=None, cell_label=None, group=None, ctx=None,
                B=None, gamma=None, best=False, tau=None, t_step_ms=None, t_verify_ms=None, t_enc_ms=None,
                round_ms=None, tps=None, ar_tps=None, x_ar=None, x_snapkv=None, hbm_GiB=None, tier="composed",
                status="ok", extrapolated=False, prov={}, whatif=[])
    base.update(kw)
    return base


def _gamma_rows(common, B, tau, step, vf, enc, gammas):
    """rows for every gamma of one (draft, cell, B); best gamma by model.best_gamma (same tie rule as the scripts)"""
    tb, gb = M.best_gamma(B, tau, step, vf, enc, gammas)
    rows = []
    for g in gammas:
        tps = tb if g == gb else M.tps_at(B, tau[g], g, step, vf, enc)
        rows.append(_row(**common, gamma=g, best=(g == gb), tau=tau[g], t_step_ms=step, t_verify_ms=vf[g], t_enc_ms=enc,
                         round_ms=M.round_ms(g, step, vf, enc), tps=tps))
    return rows


def _finish(rows, ar, snap_best):
    for r in rows:
        r["ar_tps"] = ar
        if r["tps"] is not None:
            r["x_ar"] = r["tps"] / ar
            r["x_snapkv"] = r["tps"] / snap_best if snap_best else None
    return rows


TENC_NOTE = ("configs/defaults.toml model.tenc = 0.41 ms is a stale constant: the CUDA VQ encoder measured 0.022-0.12 ms "
             "per round (results/E11/gov_e2e_h200_v2/raw, 32k B1-B8), i.e. the constant is 3-19x the measured cost; "
             "--tenc measured uses the measured per-(ctx, B) median instead")
GEN_DEFAULT = 256  # HBM column of fast rows: P = cell ctx, gen = 256 unless --gen


def tenc_of(mode, tenc, TM, ctx, B):
    """(t_enc ms or None, provenance) for a VQ row: cfg constant, or the measured per-(ctx, B) CUDA-encoder median"""
    if mode == "cfg":
        return tenc, f"configs/defaults.toml model.tenc = {tenc} (--tenc cfg; stale constant, see TENC_NOTE)"
    m = TM.get((ctx, B))
    if m is None:
        return None, f"tenc measured missing: no CUDA-encoder e2e run at ctx {ctx} B{B} in {', '.join(SC.rel(d) for d in SRC.TENC_DIRS)}"
    return m["ms"], (f"measured (--tenc measured): median encode_s / rounds = {m['ms']:.4f} ms over {m['n']} VQ runs "
                     f"(all gamma / gen / timed reps) at ctx {ctx} B{B}, range [{m['min']:.4f}, {m['max']:.4f}] ms, "
                     f"{m['src']}")


def hbm_row(parsed, ctx, gen, gmax, B):
    """(hbm GiB dict, provenance, unknown) of a fast row: sum over the per-layer parsed drafts (1 entry = all 32 layers)"""
    out, unknown = {}, False
    per_layer = len(parsed) > 1
    for li, p in enumerate(parsed):
        h = SRC.hbm_bytes(p, ctx, gen, gmax, B, layers=1 if per_layer else M.N_LAYERS, model_state=li == 0)
        for k, v in h.items():
            out[k] = None if (v is None or out.get(k, 0) is None) else out.get(k, 0) + v
        unknown |= h["total"] is None
    T, Tc = SRC.alloc_tokens(ctx, gen, gmax)
    prov = (f"formula sources.hbm_bytes{' summed over layers (layers=1)' if per_layer else ''}, e2e allocation with "
            f"P = cell ctx {ctx}, gen {gen} (--gen), gmax {gmax}: target T = {T}, draft Tc = {Tc} tokens"
            + ("; hbm unknown (draft not parsed)" if unknown else ""))
    return {k: (None if v is None else v / SC.GiB) for k, v in out.items()}, prov, unknown


def _hbm_status(status, unknown):
    return status + "; hbm unknown (draft not parsed)" if unknown else status


# ------------------------------------------------------------------ uniform
def uniform(cells, drafts, Bs, kernel=M.DEFAULT_RULE, gammas=None, tenc=None, whatif_us=None, snap_fi=False,
            tenc_mode="cfg", gen=GEN_DEFAULT):
    gam, te, _, _ = M.load_model_cfg()
    gammas, tenc = tuple(gammas or gam), (te if tenc is None else tenc)
    G, T = M.load_grid(), M.kernel_table(kernel)
    fi = M.snap_fi_table() if snap_fi else {}
    TM = SRC.measured_tenc() if tenc_mode == "measured" else {}
    rows = []
    for grp, lab, ctx, D, cid in cells:
        for B in Bs:
            e = M.grid_cell(G, ctx, B)
            cr = []
            for key in drafts:
                p = SRC.parse_draft(key)
                hb, hprov, hunk = hbm_row([p], ctx, gen, max(gammas), B)
                common = dict(draft=key, label=label(key), kind=p["kind"], cell=cid, cell_label=lab, group=grp, ctx=ctx,
                              B=B, hbm_GiB=hb, prov={"tau": f"{SRC.tau_src(cid)}#{key}", "hbm": hprov}, whatif=[])
                hs = lambda st: _hbm_status(st, hunk)  # noqa: E731
                if e is None:
                    cr.append(_row(**dict(common, prov=dict(common["prov"], t_step=f"{GRID_SRC}: no {ctx}_B{B}")),
                                   status=hs("step constants missing")))
                    continue
                si = SRC.step_issue(p)
                if si:
                    cr.append(_row(**dict(common, prov=dict(common["prov"], t_step=f"{GRID_SRC}#{ctx}_B{B} does not "
                                                                           f"apply: {si}")),
                                   status=hs("step constants missing")))
                    continue
                if key not in D or not M.has_tau(D[key], gammas):
                    cr.append(_row(**common, status=hs("tau missing")))
                    continue
                vf = M.verify_ms(e, gammas)
                prov = dict(common["prov"], verify=f"{GRID_SRC}#{ctx}_B{B}.e2e_mean.verify")
                if p["kind"] == "snapkv":
                    if snap_fi:
                        fu = fi.get((ctx, B))
                        if fu is None:  # speedup_ar.py --snap_fi refuses (KeyError); no silent plain snap_step
                            cr.append(_row(**dict(common, prov=dict(prov, t_step="results/E11/snapsched/h200_raw.json: "
                                                                    f"no SnapKV-4096 non-ours case n {ctx} B {B}")),
                                           status=hs(f"snap_fi missing for ({ctx}, {B})")))
                            continue
                        st = M.snap_step(G, ctx, B, fu)
                        common["tier"] = "predicted"  # FI swap is an [I] estimate
                        prov.update(t_step=f"{GRID_SRC}#{ctx}_B{B}.e2e_mean.snap_step - 32 x (snapkv_attn_us - "
                                           f"results/E11/snapsched FI best {fu:.3f} us) [I]")
                    else:
                        st = M.snap_step(G, ctx, B)
                        prov.update(t_step=f"{GRID_SRC}#{ctx}_B{B}.e2e_mean.snap_step")
                    enc = 0.0
                    prov.update(t_enc="0 (SnapKV)")
                elif p["kind"] == "vq":
                    nm = SRC.l4_name(p)
                    us = M.kernel_us(T, nm, ctx, B) if nm else None
                    tier = "composed"
                    if us is None:
                        why = SRC.kernel_issue(p) or f"no measured {nm}|{ctx}|{B} under rule {kernel}"
                        if whatif_us is None:
                            cr.append(_row(**dict(common, prov=dict(prov, kernel=f"no measured L4 kernel: {why}")),
                                           status=hs("kernel missing")))
                            continue
                        us, tier = whatif_us, "predicted"
                        common["whatif"] = [f"kernel us = {whatif_us} (what-if)"]
                        prov["kernel"] = f"what-if --whatif_us {whatif_us} ({why})"
                    else:
                        prov["kernel"] = f"{M.kernel_src(kernel)}#{nm}|{ctx}|{B} = {us:.3f} us"
                    enc, prov["t_enc"] = tenc_of(tenc_mode, tenc, TM, ctx, B)
                    if enc is None:
                        cr.append(_row(**dict(common, prov=prov), status=hs("tenc measured missing")))
                        continue
                    st = M.vq_step(e, us)
                    prov.update(t_step=f"{GRID_SRC}#{ctx}_B{B}.e2e_mean.rest + max(win, 0) + 32 x kernel us / 1000")
                    common["tier"] = tier
                else:
                    cr.append(_row(**common, status=hs(f"draft kind {p['kind']} not modelled")))
                    continue
                common["prov"] = prov
                cr += [dict(r, status=hs(r["status"])) for r in
                       _gamma_rows(common, B, M.tau_by_g(D[key], gammas), st, vf, enc, gammas)]
            snap = [r["tps"] for r in cr if r["draft"] == SNAP and r["best"]]
            rows += _finish(cr, M.ar_tps(e, B) if e else None, snap[0] if snap else None) if e else cr
    return rows


def compare_speedup_ar(rows, path):
    """max |x_ar(fast best) - sp(speedup_ar json)| over all (cell, B, draft) and gamma agreement"""
    S = json.load(open(path))
    best = {(r["cell_label"], r["B"], r["label"]): r for r in rows if r["best"]}
    diffs, gmis, n, miss = [], 0, 0, []
    for s in S:
        for name, sp in s["sp"].items():
            r = best.get((s["cell"], s["B"], name))
            if r is None:
                miss.append((s["cell"], s["B"], name))
                continue
            n += 1
            diffs.append(abs(r["x_ar"] - sp))
            gmis += r["gamma"] != s["gamma"][name]
    return dict(file=SC.rel(path), n=n, max_abs_diff=max(diffs) if diffs else None, gamma_mismatch=gmis, missing=miss)


# ------------------------------------------------------------------ independent
def parse_layers(spec):
    """'P12' (all 32) | 'P12*31,P0' | path to a json list"""
    if os.path.exists(spec):
        L = json.load(open(spec))
    else:
        L = []
        for part in spec.split(","):
            nm, _, n = part.strip().partition("*")
            L += [nm] * (int(n) if n else (M.N_LAYERS if "," not in spec else 1))
    if len(L) != M.N_LAYERS:
        raise SystemExit(f"--layers gives {len(L)} layers, need {M.N_LAYERS}")
    return L


def qname_draft(q):
    """quality-json config name ('P12', 'KP15/VP13', 'P12g2', 'P12sh') -> parsed draft"""
    if "/" in q:
        k, v = q.split("/")
        return dict(kind="vq", tag=q, k_tpl=k[1:].lower(), v_tpl=v[1:].lower(), share=1, N=SRC.BLOCK_N, R=128)
    p = SRC.parse_draft(f"vqpkm_{q.lower()}b128kvL1+r128")
    return p


def load_quality(path):
    q = json.load(open(path))
    A = {}
    for r in q["rows"]:
        A.setdefault(r["config"], {})[r["layer"]] = r["attn"]
    return A


def ceil_fit(x, y, g, eps=0.05):
    """curve.py fit_ceil (g + 1 - tau = A p^b, log-log least squares), clipped to [1, g + 1]"""
    c = g + 1.0
    b, a = np.polyfit(np.log(x), np.log(np.maximum(c - np.asarray(y, float), eps)), 1)
    return lambda z: float(np.clip(c - np.exp(a + b * math.log(z)), 1.0, c)), (float(a), float(b))


def monotone(tau, gammas):
    """cumulative max over increasing gamma: tau_g non-decreasing in g (raw per-gamma values kept by the caller)"""
    out, run = {}, None
    for g in sorted(gammas):
        run = tau[g] if run is None else max(run, tau[g])
        out[g] = run
    return out


def independent(cell_ids, layers, Bs, quality, fit_quality=None, kernel=M.DEFAULT_RULE, gammas=None, tenc=None,
                whatif_us=None, tenc_mode="cfg", gen=GEN_DEFAULT):
    gam, te, _, _ = M.load_model_cfg()
    gammas, tenc = tuple(gammas or gam), (te if tenc is None else tenc)
    G, T = M.load_grid(), M.kernel_table(kernel)
    TM = SRC.measured_tenc() if tenc_mode == "measured" else {}
    Q = load_quality(quality)
    FQ = load_quality(fit_quality) if fit_quality else Q
    miss = sorted({q for q in layers if q not in Q})
    if miss:
        raise SystemExit(f"templates {miss} not in {quality} (has {sorted(Q)})")
    proxy = sum(Q[q][li] for li, q in enumerate(layers)) / M.N_LAYERS
    C = json.load(open(CURVE))
    parsed = [qname_draft(q) for q in layers]
    names = [SRC.l4_name(p) for p in parsed]
    mix = ",".join(f"{q}*{layers.count(q)}" for q in dict.fromkeys(layers))
    rows, fitinfo = [], {}
    for cid in cell_ids:
        grp, lab, ctx, _ = SRC.load_cell(cid)
        task = cid.split(":")[1]
        cname = f"{task}_{ctx // 1024}k"
        if cname not in C["tau"]:
            raise SystemExit(f"{cid}: no tau in {SC.rel(CURVE)} (cells {list(C['tau'])})")
        tau_c = C["tau"][cname]
        # fit points: uniform k-means templates with tau in this cell and a 32-layer mean in the fit quality json
        pts = [(t, sum(FQ[t.upper()].values()) / len(FQ[t.upper()])) for t in SRC.TEMPLATES
               if t in tau_c and t.upper() in FQ and len(FQ[t.upper()]) == M.N_LAYERS]
        xs = [x for _, x in pts]
        fits = {g: ceil_fit(xs, [tau_c[t][f"tau_g{g}"] for t, _ in pts], g) for g in gammas}
        fi = {}
        for g in gammas:  # per (cell, gamma): x range of the fit points, in-sample residual (max |pred / y - 1|)
            res = [100 * abs(fits[g][0](x) / tau_c[t][f"tau_g{g}"] - 1) for t, x in pts]
            fi[g] = dict(a=fits[g][1][0], b=fits[g][1][1], n=len(pts), x_min=min(xs), x_max=max(xs),
                         resid_max_pct=max(res), extrapolated=not (min(xs) <= proxy <= max(xs)))
        extrap = fi[gammas[0]]["extrapolated"]
        tau_raw = {g: fits[g][0](proxy) for g in gammas}
        tau = monotone(tau_raw, gammas)
        fitinfo[cid] = dict(templates=[t for t, _ in pts], proxy=proxy, extrapolated=extrap, per_gamma=fi,
                            tau_raw=tau_raw, tau=tau, monotone_changed=[g for g in gammas if tau[g] != tau_raw[g]])
        status_ok = "ok (τ proxy extrapolated)" if extrap else "ok"
        for B in Bs:
            e = M.grid_cell(G, ctx, B)
            hb, hprov, hunk = hbm_row(parsed, ctx, gen, max(gammas), B)
            hs = lambda st: _hbm_status(st, hunk)  # noqa: E731
            common = dict(draft=f"layers[{mix}]", label=f"per-layer {mix}", kind="vq", mode="independent", cell=cid,
                          cell_label=lab, group=grp, ctx=ctx, B=B, hbm_GiB=hb, tier="predicted", whatif=[],
                          extrapolated=extrap,
                          prov={"tau": f"fit ceil per gamma on {len(pts)} uniform k-means templates "
                                       f"({','.join(t for t, _ in pts)}): x = 32-layer mean attn of "
                                       f"{SC.rel(fit_quality or quality)} (sha {SC.sha(fit_quality or quality)}), "
                                       f"y = {SC.rel(CURVE)}#tau.{cname}; mix proxy = mean_l attn(layer l, template_l) "
                                       f"of {SC.rel(quality)} = {proxy:.5f}"
                                       + (f" OUTSIDE the fit x range [{min(xs):.5f}, {max(xs):.5f}] (extrapolated)"
                                          if extrap else f" inside the fit x range [{min(xs):.5f}, {max(xs):.5f}]"),
                                "fit": {g: dict(fi[g]) for g in gammas},
                                "tau_raw": tau_raw,
                                "tau_monotone": "cumulative max over gamma applied (tau non-decreasing in gamma); "
                                                f"changed gammas {fitinfo[cid]['monotone_changed'] or 'none'}",
                                "hbm": hprov})
            if e is None:
                rows.append(_row(**common, status=hs("step constants missing")))
                continue
            us = [M.kernel_us(T, nm, ctx, B) if nm else None for nm in names]
            lack = [li for li, u in enumerate(us) if u is None]
            meas = sorted({layers[i] for i, u in enumerate(us) if u is not None})
            if lack:
                why = sorted({f"{layers[i]}: {SRC.kernel_issue(parsed[i]) or f'no {names[i]}|{ctx}|{B}'}" for i in lack})
                if whatif_us is None:
                    rows.append(_row(**dict(common, prov=dict(common["prov"], kernel=f"no measured L4 kernel for layers "
                                                              f"{lack} ({'; '.join(why)})")),
                                     status=hs("kernel missing")))
                    continue
                us = [whatif_us if u is None else u for u in us]
                common["whatif"] = [f"kernel us = {whatif_us} for layers {lack} (what-if)"]
            ksrc = (f"{M.kernel_src(kernel)} for templates {meas}" if meas else "") + \
                   (("; " if meas else "") + f"what-if --whatif_us {whatif_us} for templates "
                    f"{sorted({layers[i] for i in lack})} (layers {lack})" if lack else "")
            enc, enc_prov = tenc_of(tenc_mode, tenc, TM, ctx, B)
            vf = M.verify_ms(e, gammas)
            common["prov"] = dict(common["prov"], kernel=ksrc,
                                  t_step=f"{GRID_SRC}#{ctx}_B{B}.e2e_mean.rest + max(win, 0) + sum_l kernel us / 1000",
                                  verify=f"{GRID_SRC}#{ctx}_B{B}.e2e_mean.verify", t_enc=enc_prov)
            if enc is None:
                rows.append(_row(**common, status=hs("tenc measured missing")))
                continue
            st = M.vq_step_layers(e, us)
            # same-cell SnapKV (measured tau, composed) for x SnapKV
            D = SRC.load_cell(cid)[3]
            sb = M.best_gamma(B, M.tau_by_g(D[SNAP], gammas), M.snap_step(G, ctx, B), vf, 0.0, gammas)[0] \
                if SNAP in D and M.has_tau(D[SNAP], gammas) else None
            rows += _finish([dict(r, status=hs(status_ok)) for r in _gamma_rows(common, B, tau, st, vf, enc, gammas)],
                            M.ar_tps(e, B), sb)
    return rows, dict(proxy=proxy, layers=layers, quality=SC.rel(quality), quality_sha=SC.sha(quality), fits=fitinfo)


def fit_lines(info, gammas):
    """md header lines of the independent tau proxy: fit range, in-sample residual, extrapolation, monotone fix"""
    L = ["- τ proxy (tier predicted): per (cell, γ) ceil fit; the predicted τ is made non-decreasing in γ (cumulative "
         "max over γ; raw per-γ values in prov.tau_raw).", "",
         "| cell | fit templates | fit x range | mix proxy | extrapolated | " +
         " | ".join(f"resid γ{g} (max abs %)" for g in gammas) + " | τ raw → used | monotone changed γ |",
         "|" + "---|" * (6 + len(gammas))]
    for cid, f in info["fits"].items():
        g0 = f["per_gamma"][gammas[0]]
        L.append(f"| {cid} | {','.join(f['templates'])} | [{g0['x_min']:.5f}, {g0['x_max']:.5f}] | {f['proxy']:.5f} | "
                 f"{'**yes**' if f['extrapolated'] else 'no'} | " +
                 " | ".join(f"{f['per_gamma'][g]['resid_max_pct']:.1f}" for g in gammas) + " | " +
                 ", ".join(f"γ{g} {f['tau_raw'][g]:.2f}→{f['tau'][g]:.2f}" for g in gammas) + " | " +
                 (",".join(map(str, f["monotone_changed"])) or "–") + " |")
    return L + [""]


def default_quality():
    for q in QUALITY_DEFAULT:
        if os.path.exists(q):
            return q
    raise SystemExit("no quality json found: give --quality")


def gap_vs_uniform(irows, urows):
    """independent rows vs uniform rows of the same template, per (cell, B, gamma): t_step max |diff| (must be 0: same
    kernel cost on every layer) and the tau / tok/s gap in % (independent / uniform - 1; the proxy-fit error, expected
    non-zero). Best-gamma tok/s gap per (cell, B) too."""
    U = {(r["cell"], r["B"], r["gamma"]): r for r in urows if r["tps"] is not None}
    d_st, d_tau, d_tps = [], [], []
    for r in irows:
        u = U.get((r["cell"], r["B"], r["gamma"]))
        if u is None or r["tps"] is None:
            continue
        d_st.append(abs(r["t_step_ms"] - u["t_step_ms"]))
        d_tau.append(100 * (r["tau"] / u["tau"] - 1))
        d_tps.append(100 * (r["tps"] / u["tps"] - 1))
    ib = {(r["cell"], r["B"]): r["tps"] for r in irows if r["best"] and r["tps"] is not None}
    ub = {(r["cell"], r["B"]): r["tps"] for r in urows if r["best"] and r["tps"] is not None}
    d_best = [100 * (ib[k] / ub[k] - 1) for k in ib if k in ub]
    s = lambda d: dict(mean=sum(d) / len(d), min=min(d), max=max(d)) if d else None  # noqa: E731
    return dict(n=len(d_st), t_step_max_abs_diff_ms=max(d_st) if d_st else None, tau_pct=s(d_tau), tps_pct=s(d_tps),
                best_tps_pct=s(d_best), n_best=len(d_best))


def gap_line(g, template):
    f = lambda d: "–" if d is None else f"{d['mean']:+.2f} % mean [{d['min']:+.2f}, {d['max']:+.2f}]"  # noqa: E731
    return (f"independent all-{template} vs uniform {template} (measured τ), {g['n']} (cell, B, γ) rows: t_step max |Δ| "
            f"{g['t_step_max_abs_diff_ms']} ms; τ gap {f(g['tau_pct'])}; tok/s gap {f(g['tps_pct'])}; best-γ tok/s gap "
            f"{f(g['best_tps_pct'])} over {g['n_best']} (cell, B) (gap = proxy-fit error, not a reproduction)")
