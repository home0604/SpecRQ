"""Common row schema of specrq.eval (fast and real), fidelity tiers, model assumptions, md / json output.

One row per (draft config, composition mode, task cell, ctx, B, gamma). Fields:
  draft, label, kind, mode, cell, cell_label, group, ctx, B, gamma, best (gamma is the best of the row's gammas),
  tau, t_step_ms, t_verify_ms, t_enc_ms, round_ms, tps, ar_tps, x_ar, x_snapkv,
  hbm_GiB {target_kv, draft_codes, block_mean, codebooks, snap_idx, total} (x B; e2e allocation T = ceil64(P + gen +
  2 gmax + 2) target tokens, ceil128(T) draft tokens; fast: P = cell ctx, gen = --gen (256); real: the run's P / gen;
  draft fields and total None when the draft is not parsed),
  tier (predicted | composed | measured), status ('ok' | 'ok (τ proxy extrapolated)' | 'kernel missing' | 'tau missing' |
  'step constants missing' | 'tenc measured missing' | 'snap_fi missing for (ctx, B)' | ...; '; hbm unknown (draft not
  parsed)' appended when the HBM is unknown), extrapolated (independent: mix proxy outside the fit x range),
  prov {field: 'file#key' | 'fit ...' | 'whatif ...'}, whatif [flags]
real rows add: gen, rep, P, tps_incl, x_ar_incl, breakeven_gen_vs_ar, breakeven_gen_vs_snapkv, prefill_s, compress_s,
  other_ms (accept + host per round, not in the model), hbm_meas_GiB {target_kv, draft (e2e_vqb draft_theory),
  peak_decode}; with --fast: err {tau, round, round_core (excl. t_enc and other), step, verify, tenc, tenc_ms, other_ms,
  contributions c_step / c_verify / c_enc / c_other (share of the fast round; they add up to round), tps}.
"""
import hashlib
import json
import os

from .model import REPO

TIERS = ("predicted", "composed", "measured")
TIER_DEF = {
    "predicted": "any input is a proxy tau (results/E11/tau_pred/curve.json ceil fit on the attn proxy), a static cost or "
                 "a what-if us",
    "composed": "measured tau + measured kernel / step constants combined by the model (today's speedup_ar)",
    "measured": "real end-to-end run (e2e_vqb.py, all_active accounting)",
}
ASSUMPTIONS = {
    "A1": "tau is independent of B, and teacher-forced tau (lb_tau) = generation tau",
    "A2": "additive step: t_step = REST + WIN + sum of per-layer kernel us; no launch gaps, no overlap",
    "A3": "verify(g) = batch-grid e2e verify of g + 1 tokens; t_enc = constant per round (configs/defaults.toml "
          "model.tenc = 0.41 ms, stale: 3-19x the CUDA encoder measured in gov_e2e_h200_v2; fast --tenc measured uses the "
          "measured per-(ctx, B) median), 0 for SnapKV; accept / host time per round not modelled",
}
GiB = 2 ** 30


def space():
    """(search_space.toml validated, None) or (None, warning). Nothing is swallowed silently: the warning goes into
    eval_meta and the report header says 'search_space.toml not loaded'."""
    try:
        from specrq.space import load
        return load(), None
    except Exception as e:  # noqa: BLE001  (python < 3.11, a broken toml or a failed validation)
        return None, f"{type(e).__name__}: {e}"


def eval_meta():
    """tiers / assumptions / composition modes, from configs/search_space.toml [evaluation] / [composition]; the module
    defaults (TIER_DEF / ASSUMPTIONS) only when the toml is not loaded, and then space_warning says why"""
    t, warn = space()
    ev = (t or {}).get("evaluation", {})
    comp = (t or {}).get("composition", {})
    return dict(tiers=ev.get("tiers", TIER_DEF), assumptions=ev.get("assumptions", ASSUMPTIONS),
                composition={k: v.get("status") for k, v in comp.items() if isinstance(v, dict)},
                composition_default=comp.get("default"), space_loaded=t is not None, space_warning=warn)


def space_warning_lines(meta):
    if meta.get("space_loaded", True):
        return []
    return [f"**WARNING: search_space.toml not loaded** ({meta['space_warning']}); tiers / assumptions below are the "
            "specrq/eval/schema.py fallbacks and the composition modes are unknown.", ""]


def sha(path):
    try:
        return hashlib.sha256(open(path, "rb").read()).hexdigest()[:12]
    except OSError:
        return None


def rel(path):
    p = os.path.abspath(path)
    return os.path.relpath(p, REPO) if p.startswith(REPO + os.sep) else p


def gib(d):
    return {k: v / GiB for k, v in d.items()}


def f(x, fmt):
    return "–" if x is None else format(x, fmt)


def md_rows(rows, real=False):
    head = ["cell", "B", "draft", "mode", "γ", "τ", "t_step", "t_verify", "t_enc", "round ms", "tok/s", "× AR",
            "× SnapKV", "HBM GiB", "tier", "status"]
    if real:
        head += ["HBM meas. draft GiB", "gen", "tok/s incl.", "× AR incl.", "break-even vs AR"]
    L = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for r in rows:
        c = [r["cell_label"], str(r["B"]), r["label"] + (" *" if r.get("best") else ""), r["mode"], str(r["gamma"] or "–"),
             f(r.get("tau"), ".2f"), f(r.get("t_step_ms"), ".3f"), f(r.get("t_verify_ms"), ".3f"),
             f(r.get("t_enc_ms"), ".3f"), f(r.get("round_ms"), ".2f"), f(r.get("tps"), ".1f"), f(r.get("x_ar"), ".3f"),
             f(r.get("x_snapkv"), ".3f"), f((r.get("hbm_GiB") or {}).get("total"), ".2f"), r["tier"], r["status"]]
        if real:
            c += [f((r.get("hbm_meas_GiB") or {}).get("draft"), ".3f"), str(r.get("gen")), f(r.get("tps_incl"), ".1f"), f(r.get("x_ar_incl"), ".3f"),
                  f(r.get("breakeven_gen_vs_ar"), ".0f")]
        L.append("| " + " | ".join(c) + " |")
    return L


def write(out, meta, rows, md_lines):
    """out = path prefix: <out>.json (meta + rows) and <out>.md; None -> md to stdout"""
    if out is None:
        print("\n".join(md_lines))
        return
    os.makedirs(os.path.dirname(os.path.abspath(out)) or ".", exist_ok=True)
    json.dump(dict(meta=meta, rows=rows), open(out + ".json", "w"), indent=1)
    open(out + ".md", "w").write("\n".join(md_lines) + "\n")
    print(f"wrote {out}.json, {out}.md ({len(rows)} rows)")


def meta_lines(meta):
    L = ["## Model assumptions", ""] + [f"- **{k}:** {v}" for k, v in meta["assumptions"].items()]
    L += ["", "## Fidelity tiers", ""] + [f"- **{k}:** {v}" for k, v in meta["tiers"].items()]
    return L + [""]
