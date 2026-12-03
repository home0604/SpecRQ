"""specrq.eval real: plan an H200 e2e run (preset toml + command; runs nothing) and report finished e2e runs (tier measured).

report reads the raw per-shape jsons of experiments/26_magicvq/run_e2e_govreport_h200.sh (one fresh process per shape):
  <dir>/run_<prefix>_b<B>_g<gen>[_r<k>]_<task>_ctx<ctx>_B<B>.json   (dir = results/E11/{gov_e2e_h200_v2,gov_e2e_h200,
  pg_e2e_h200}/raw or the runner's e2e_real dir). Per config: medians over the timed reps (as e2e_govreport_summarize.py):
  tok/s, tau = tokens / (rounds x B), per-round draft / verify / encode / (accept + host) ms; prefill + compression from
  the same process. incl. tok/s = B gen / (prefill + compress + B gen / tok/s); break-even gen vs AR =
  compress / (B (1/AR - 1/tok/s)) (summarizer convention).
With --fast <fast report json>: per row model error = real / fast - 1 of tau, round time and tok/s (same draft, cell, B,
gamma), kept per cell type.
"""
import glob
import json
import os
import statistics as st

from . import model as M
from . import schema as SC
from . import sources as SRC

RUN_RE = SRC.E2E_RUN_RE
# e2e task -> fast cell id (teacher-forced tau of the same prompts / protocol)
TASK_CELL = {("lbcite_govreport", 32768): "e44bench:lbcite_govreport:32768"}
RUNNER = "experiments/26_magicvq/run_e2e_govreport_h200.sh"


# ------------------------------------------------------------------ report
def parse_dir(d):
    runs = []
    for f in sorted(glob.glob(os.path.join(d, "run_*.json"))):
        m = RUN_RE.search(os.path.basename(f))
        if m:
            runs.append((m, f))
    if not runs:
        raise SystemExit(f"no run_<prefix>_b<B>_g<gen>..._ctx<ctx>_B<B>.json in {d}")
    return runs


def report(d, fast_json=None):
    fast = {}
    if fast_json:
        for r in json.load(open(fast_json))["rows"]:
            if r["tps"] is not None and r["mode"] == "uniform":
                fast[(r["cell"], r["draft"].split("@")[0], r["B"], r["gamma"])] = r
    rows, missing = [], set()
    for m, f in parse_dir(d):
        B, gen, rep, task, ctx = int(m["B"]), int(m["gen"]), int(m["rep"] or 1), m["task"], int(m["ctx"])
        R = json.load(open(f))
        cfgs = R["configs"]
        if "ar" not in cfgs:
            missing.add(f"{os.path.basename(f)}: no AR config")
            continue
        ar = st.median(x["tok_per_s"] for x in cfgs["ar"]["runs"])
        P = R["prefill"]["total_s"]
        ntok = B * gen
        T_ar = P + ntok / ar
        Pp = R["prefill"].get("P", ctx)
        Pm = max(Pp) if isinstance(Pp, list) else Pp
        gmax = max([int(k.split(":")[1].split("@")[0]) for k in cfgs if k != "ar" and k.split(":")[-1].split("@")[0].isdigit()]
                   or [1])
        cid = TASK_CELL.get((task, ctx), f"e2e:{task}:{ctx}")
        lab = f"{task} {ctx // 1024}k (e2e)"
        cr = []
        for c, v in cfgs.items():
            if c == "ar" or "all_active" not in v:
                continue
            name, _, g = c.partition(":")
            g = int(g.split("@")[0]) if g and g.split("@")[0].isdigit() else None
            p = SRC.parse_draft(name)
            aa = v["all_active"]
            runs = aa["runs"]
            med = lambda k: st.median(x[k] for x in runs)  # noqa: E731
            lack = [k for k in ("rounds", "tok_per_s", "draft_s", "verify_s", "accept_s", "encode_s", "host_s")
                    if any(k not in x for x in runs)] + ([] if "tau" in aa else ["all_active.tau"])
            if lack:
                missing.add(f"{os.path.basename(f)} {c}: real output lacks {lack} (no per-round time / tau row)")
                continue
            rounds = med("rounds")
            tps = med("tok_per_s")
            ms = {k: med(k + "_s") / rounds * 1e3 for k in ("draft", "verify", "accept", "encode", "host")}
            cs = v["compress_s"]["median"]
            T = P + cs + ntok / tps
            mem = v.get("mem", {})
            th, dth = mem.get("theory", {}), mem.get("draft_theory", {})
            hbm_meas = dict(target_kv=th.get("target_kv_bf16_GiB"), draft=dth.get("total_GiB"),
                            peak_decode=mem.get("peak_decode_GiB"))
            hb = SRC.hbm_bytes(p, Pm, gen, gmax, B)
            hunk = hb["total"] is None
            r = dict(draft=name, label=name, kind=p["kind"], mode="uniform", cell=cid, cell_label=lab, group="e2e",
                     ctx=ctx, B=B, gamma=g, best=False, tau=aa["tau"], t_step_ms=ms["draft"] / g if g else None,
                     t_verify_ms=ms["verify"], t_enc_ms=ms["encode"], other_ms=ms["accept"] + ms["host"],
                     round_ms=sum(ms.values()), tps=tps, ar_tps=ar, x_ar=tps / ar, x_snapkv=None,
                     hbm_GiB={k: (None if x is None else x / SC.GiB) for k, x in hb.items()}, hbm_meas_GiB=hbm_meas,
                     tier="measured", status="hbm unknown (draft not parsed)" if hunk else "ok", gen=gen, rep=rep, P=Pm, prefill_s=P, compress_s=cs, tps_incl=ntok / T, x_ar_incl=T_ar / T,
                     breakeven_gen_vs_ar=(cs / (B * (1 / ar - 1 / tps)) if tps > ar else None), whatif=[],
                     prov={"run": f"{SC.rel(f)}#configs.{c}.all_active (median of {len(runs)} reps)",
                           "ar": f"{SC.rel(f)}#configs.ar.runs (median)", "prefill": f"{SC.rel(f)}#prefill.total_s",
                           "hbm": (f"formula sources.hbm_bytes, e2e allocation P {Pm} gen {gen} gmax {gmax}"
                                   + ("; hbm unknown (draft not parsed): see hbm_meas_GiB.draft" if hunk else "")
                                   + "; measured in hbm_meas_GiB (e2e_vqb mem theory / draft_theory)")})
            cr.append(r)
        sn = [r for r in cr if r["kind"] == "snapkv"]
        sbest = max(sn, key=lambda r: r["tps"]) if sn else None
        for kind in {r["kind"] for r in cr}:
            for nm in {r["draft"] for r in cr if r["kind"] == kind}:
                grp = [r for r in cr if r["draft"] == nm]
                max(grp, key=lambda r: r["tps"])["best"] = True
        for r in cr:
            if sbest:
                r["x_snapkv"] = r["tps"] / sbest["tps"]
                if r["kind"] != "snapkv" and r["tps"] > sbest["tps"]:
                    r["breakeven_gen_vs_snapkv"] = (r["compress_s"] - sbest["compress_s"]) / (B * (1 / sbest["tps"] - 1 / r["tps"]))
            if fast_json:
                fr = fast.get((cid, r["draft"], B, r["gamma"]))
                if fr is None:
                    r["err"] = None
                    missing.add(f"fast: no row for cell {cid}, draft {r['draft']}, B{B}, γ{r['gamma']} ("
                                + fast_inputs(task, ctx, B, r["draft"]) + ")")
                else:
                    r["err"] = err_split(r, fr)
        rows += cr
    return rows, sorted(missing)


def err_split(r, fr):
    """real / fast - 1 of tau, round, step, verify, t_enc and tok/s; round_core = round excl. t_enc and other (step +
    verify only); c_* = (real - fast) of each round term / fast round, so c_step + c_verify + c_enc + c_other = round
    error exactly and offsetting errors stay visible (fast models other = 0)."""
    g, F = r["gamma"], fr["round_ms"]
    core_r = g * r["t_step_ms"] + r["t_verify_ms"]
    core_f = g * fr["t_step_ms"] + fr["t_verify_ms"]
    return dict(tau=r["tau"] / fr["tau"] - 1, round=r["round_ms"] / F - 1, round_core=core_r / core_f - 1,
                tps=r["tps"] / fr["tps"] - 1, step=r["t_step_ms"] / fr["t_step_ms"] - 1,
                verify=r["t_verify_ms"] / fr["t_verify_ms"] - 1,
                tenc=(r["t_enc_ms"] / fr["t_enc_ms"] - 1) if fr["t_enc_ms"] else None,
                tenc_ms=r["t_enc_ms"] - fr["t_enc_ms"], other_ms=r["other_ms"],
                c_step=g * (r["t_step_ms"] - fr["t_step_ms"]) / F, c_verify=(r["t_verify_ms"] - fr["t_verify_ms"]) / F,
                c_enc=(r["t_enc_ms"] - fr["t_enc_ms"]) / F, c_other=r["other_ms"] / F,
                fast_tier=fr["tier"], fast_tau=fr["tau"], fast_round_ms=fr["round_ms"], fast_tps=fr["tps"],
                fast_t_step=fr["t_step_ms"], fast_t_verify=fr["t_verify_ms"], fast_t_enc=fr["t_enc_ms"],
                fast_t_enc_prov=fr.get("prov", {}).get("t_enc"))


def fast_inputs(task, ctx, B, draft):
    """which fast input is missing for an e2e (task, ctx, B, draft)"""
    out = []
    if (task, ctx) not in TASK_CELL:
        out.append(f"no teacher-forced tau cell mapped for e2e task {task} ctx {ctx} (real.TASK_CELL; e44km pg19 is "
                   f"128k only and uses other prompts)")
    if M.grid_cell(M.load_grid(), ctx, B) is None:
        out.append(f"no batch-grid step constants {ctx}_B{B} (REST / WIN / verify / snap_step / ar_step)")
    p = SRC.parse_draft(draft)
    if p["kind"] == "vq":
        nm = SRC.l4_name(p)
        if nm is None or M.kernel_us(M.kernel_table(M.DEFAULT_RULE), nm, ctx, B) is None:
            out.append(f"no L4 kernel cost {nm}|{ctx}|{B} ({SRC.kernel_issue(p) or 'not measured'})")
    elif p["kind"] != "snapkv":
        out.append(f"draft kind {p['kind']} not modelled by fast")
    return "; ".join(out) or "fast report was run without this cell / B / gamma"


def best_summary(rows):
    """per (cell, B, gen, rep): best SnapKV / VQ decode-only and incl. x AR (the §4.0a table)"""
    out = {}
    for r in rows:
        k = (r["cell_label"], r["B"], r["gen"], r["rep"])
        o = out.setdefault(k, {})
        kind = r["kind"]
        if kind not in o or r["tps"] > o[kind]["tps"]:
            o[kind] = r
    return out


def report_md(rows, missing, d, fast_json):
    L = [f"# specrq.eval real report: {SC.rel(d)}", "",
         "Tier **measured** (all_active decode tok/s, median of reps; one fresh process per shape). × AR = tok/s / AR "
         "tok/s of the same process. incl. = prefill + compression counted: B gen / (prefill + compress + B gen / tok/s). "
         "`*` = best γ of the draft in that process.", ""]
    S = best_summary(rows)
    L += ["## Best per shape (decode-only / incl. prefill + encode)", "",
          "| cell | B | gen | rep | AR tok/s | SnapKV × AR | SnapKV × AR incl. | VQ × AR | VQ × AR incl. | VQ / SnapKV | "
          "τ SnapKV / VQ (γ of the best config) | VQ break-even vs AR (tok/seq) | VQ break-even vs SnapKV | VQ compress s |",
          "|" + "---|" * 14]
    for (cl, B, gen, rep), o in sorted(S.items(), key=lambda kv: (kv[0][0], kv[0][2], kv[0][1], kv[0][3])):
        s, v = o.get("snapkv"), o.get("vq")
        fm = SC.f
        L.append(f"| {cl} | {B} | {gen} | {rep} | {(s or v)['ar_tps']:.1f} | {fm(s and s['x_ar'], '.3f')} | "
                 f"{fm(s and s['x_ar_incl'], '.3f')} | {fm(v and v['x_ar'], '.3f')} | {fm(v and v['x_ar_incl'], '.3f')} | "
                 f"{fm(v and s and v['tps'] / s['tps'], '.3f')} | {fm(s and s['tau'], '.2f')} (γ{s and s['gamma']}) / "
                 f"{fm(v and v['tau'], '.2f')} (γ{v and v['gamma']}) | "
                 f"{fm(v and v['breakeven_gen_vs_ar'], '.0f')} | {fm(v and v.get('breakeven_gen_vs_snapkv'), '.0f')} | "
                 f"{fm(v and v['compress_s'], '.3f')} |")
    vq = [o["vq"] for o in S.values() if "vq" in o]
    if vq:
        L += ["", f"- VQ best per shape: decode-only {min(r['x_ar'] for r in vq):.2f}–{max(r['x_ar'] for r in vq):.2f}× AR, "
              f"incl. prefill + encode {min(r['x_ar_incl'] for r in vq):.2f}–{max(r['x_ar_incl'] for r in vq):.2f}× AR."]
    L += ["", "## All rows", ""] + SC.md_rows(rows, real=True)
    if fast_json:
        L += ["", f"## Model error vs fast ({SC.rel(fast_json)}), real / fast − 1, per cell type", "",
              "Round = γ t_step + verify + t_enc (+ other = accept + host, real only). `round core` = γ t_step + verify "
              "(excl. t_enc and other). Contributions c = (real − fast) of each term / fast round, in percentage points; "
              "c_step + c_verify + c_enc + c_other = round err.", "",
              "| cell | draft | B | gen | rep | γ | τ real / fast | τ err | round ms real / fast | round err | "
              "round core err | t_step err | verify err | t_enc ms real / fast | other ms (not modelled) | "
              "c_step / c_verify / c_enc / c_other (pp) | tok/s real / fast | tok/s err |", "|" + "---|" * 18]
        for r in rows:
            e = r.get("err")
            if not e:
                continue
            L.append(f"| {r['cell_label']} | {r['label']} | {r['B']} | {r['gen']} | {r['rep']} | {r['gamma']} | "
                     f"{r['tau']:.2f} / {e['fast_tau']:.2f} | {100 * e['tau']:+.1f} % | {r['round_ms']:.2f} / "
                     f"{e['fast_round_ms']:.2f} | {100 * e['round']:+.1f} % | {100 * e['round_core']:+.1f} % | "
                     f"{100 * e['step']:+.1f} % | {100 * e['verify']:+.1f} % | {r['t_enc_ms']:.3f} / "
                     f"{e['fast_t_enc']:.3f} | {r['other_ms']:.3f} | {100 * e['c_step']:+.1f} / "
                     f"{100 * e['c_verify']:+.1f} / {100 * e['c_enc']:+.1f} / {100 * e['c_other']:+.1f} | "
                     f"{r['tps']:.1f} / {e['fast_tps']:.1f} | {100 * e['tps']:+.1f} % |")
        L += [""] + err_summary(rows)
    if missing:
        L += ["", "## Missing inputs", ""] + [f"- {x}" for x in missing]
    return L


def err_summary(rows):
    """mean / range of the errors per (cell, draft kind): never pooled across cell types"""
    grp = {}
    for r in rows:
        if r.get("err"):
            grp.setdefault((r["cell_label"], r["kind"]), []).append(r["err"])
    L = ["Error per (cell, draft kind), mean [min, max]; c_* in percentage points of the fast round:", ""]
    for (cl, k), es in sorted(grp.items()):
        def s(key, unit=" %", scale=100):
            v = [scale * e[key] for e in es if e.get(key) is not None]
            if not v:
                return "–"
            return f"{st.mean(v):+.{3 if unit == ' ms' else 1}f}{unit} [{min(v):+.{3 if unit == ' ms' else 1}f}, " \
                   f"{max(v):+.{3 if unit == ' ms' else 1}f}]"
        L.append(f"- {cl}, {k} ({len(es)} rows): τ {s('tau')}; round time {s('round')} = c_step {s('c_step', ' pp')} + "
                 f"c_verify {s('c_verify', ' pp')} + c_enc {s('c_enc', ' pp')} + c_other {s('c_other', ' pp')}; "
                 f"round excl. t_enc and other {s('round_core')} (t_step {s('step')}, verify {s('verify')}); t_enc "
                 f"real − fast {s('tenc_ms', ' ms', 1)} (t_enc err {s('tenc')}); other (accept + host, not modelled) "
                 f"{s('other_ms', ' ms', 1)}; tok/s {s('tps')}")
    return L


# ------------------------------------------------------------------ plan
def plan(name, task, ctx, drafts, shapes, gammas, prefix=None, out_dir=None, force=False):
    """write a preset toml for run_e2e_govreport_h200.sh and return (path, command, notes). Runs nothing."""
    import tomllib
    sys_path = M.R("tools")
    import importlib.util
    spec = importlib.util.spec_from_file_location("specrq_cfg", os.path.join(sys_path, "cfg.py"))
    cfgm = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cfgm)
    notes = []
    tags = []
    for dname in drafts:
        p = SRC.parse_draft(dname)
        base = dname.split("@")[0].split(":")[0]
        if p["kind"] == "snapkv":
            tags.append(base)
            continue
        if p["kind"] != "vq" or (p["k_tpl"], p["v_tpl"], p.get("share", 1)) != ("p12", "p12", 1) or \
                "kvL1+r" not in base or base.startswith("vqpL"):
            raise SystemExit(f"{dname}: e2e_vqb.py runs only d4 K256 1-stage unshared codebooks (vqp<tag>b128kvL1+r<R>; "
                             f"Fmt asserts d == 4 and sizes == [256]); parsed {p}")
        tags.append(base)
        notes.append(f"{base}: codebook file ${{paths.cb_dir}}/cb_{p['tag']}.pt (e2e_vqb.cb_path also tries "
                     f"cb_d8K256x2_post_cn_{p['tag']}.pt) must exist on the H200")
    check_tau = M.RR("E11", "e44bench", "raw", f"tau_e44bench_e2e_{task}_ctx{ctx}.json")
    vq_tags = [SRC.parse_draft(t)["tag"] for t in tags if SRC.parse_draft(t)["kind"] == "vq"]
    pre = dict(task=task, ctx=ctx, prefix=prefix or name.replace("_", ""), out=f"${{paths.results_h200}}/{name}",
               shapes=list(shapes), gen2=0, gammas=list(gammas), ref=0, cfg_gamma=tags,
               check_tau=check_tau if os.path.exists(check_tau) else "none",
               inputs=[f"${{paths.prompts}}/prompts_${{e2e.task}}_ctx${{e2e.ctx}}.json"] +
                      [f"${{paths.cb_dir}}/cb_{t}.pt" for t in vq_tags] +
                      ["${paths.cb_dir}/cb_d8K256x2_post_cn_e2enkl_w10.pt", "${paths.w4}/marlin_linears.pt"])
    if "_" in pre["prefix"]:
        raise SystemExit("prefix must not contain '_' (run file names are split on it)")
    if pre["check_tau"] == "none":
        notes.append(f"no e44bench tau json for {task} {ctx}: check_tau = none (e2e_vqb_check.py skipped)")

    def tv(v):
        if isinstance(v, str):
            return json.dumps(v, ensure_ascii=False)
        if isinstance(v, list):
            return "[" + ", ".join(tv(x) for x in v) + "]"
        return str(v)
    txt = [f"# specrq.eval real plan ({name}): {task} ctx {ctx}, drafts {', '.join(tags)}, shapes {' '.join(shapes)}, "
           f"gammas {' '.join(map(str, gammas))}.",
           f"# Launch (starfish, repo root): PRESET=<this file or its name under configs/presets> tools/run_tmux.sh {name} 0 "
           f"nestvq -- bash {RUNNER}", "[e2e]"] + [f"{k} = {tv(v)}" for k, v in pre.items()]
    body = "\n".join(txt) + "\n"
    tomllib.loads(body)
    out_dir = out_dir or M.R("configs", "presets")
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"{name}.toml")
    if os.path.exists(path) and not force:
        raise SystemExit(f"{path} exists (--force to overwrite)")
    open(path, "w").write(body)
    c = cfgm.load(preset=path)  # typo guard: only keys that exist in configs/defaults.toml
    pr = path if os.path.dirname(os.path.abspath(path)) != M.R("configs", "presets") else name
    cmd = f"PRESET={pr} tools/run_tmux.sh {name} 0 nestvq -- bash {RUNNER}"
    notes.append(f"resolved cfg hash {cfgm.cfg_hash(c)}; e2e.out = {c['e2e']['out']}; configs = ar + "
                 f"{' '.join(f'{t}:{g}' for t in tags for g in gammas)}")
    notes.append("dry check (prints the commands only): DRY=1 CUDA_VISIBLE_DEVICES=0 PRESET=... bash " + RUNNER)
    return path, cmd, notes
