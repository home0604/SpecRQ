"""python -m specrq.eval {fast | real plan | real report | selftest} ...   (see specrq/eval/README.md)"""
import argparse
import json
import os
import sys

from . import fast as F
from . import model as M
from . import real as RL
from . import schema as SC


def _fast(a):
    meta = SC.eval_meta()
    meta.update(tool="python -m specrq.eval fast", argv=sys.argv[1:], mode=a.mode, kernel_rule=a.kernel,
                kernel_rule_def=M.KERNEL_RULES[a.kernel])
    if a.mode == "joint":
        print("composition mode 'joint' is not supported (configs/search_space.toml composition.joint status "
              f"{meta['composition'].get('joint')}): needs measured tau of candidate mixes and cross-layer kernel costs")
        sys.exit(2)
    gam, tenc, c, cm = M.load_model_cfg()
    gammas = tuple(a.gammas or gam)
    meta.update(gammas=gammas, tenc=tenc, tenc_mode=a.tenc, tenc_note=F.TENC_NOTE, gen_for_hbm=a.gen,
                cfg_hash=cm.cfg_hash(c), composition_mode=a.mode)
    L = [f"# specrq.eval fast ({a.mode})", ""] + SC.space_warning_lines(meta)
    if a.mode == "uniform":
        cells = F.resolve_cells(a.cells or "speedup_ar", a.scb_json)
        rows = F.uniform(cells, a.drafts or F.DEFAULT_DRAFTS, a.Bs, a.kernel, gammas, tenc, a.whatif_us, a.snap_fi,
                         a.tenc, a.gen)
        if a.compare:
            cmpd = F.compare_speedup_ar(rows, a.compare)
            meta["compare_speedup_ar"] = cmpd
            L += [f"- reproduction of {cmpd['file']}: {cmpd['n']} (cell, B, draft) values, max |Δ × AR| = "
                  f"{cmpd['max_abs_diff']:.3g}, best-γ mismatches {cmpd['gamma_mismatch']}, missing {len(cmpd['missing'])}"
                  f" (kernel rule `{a.kernel}`; a speedup_ar json reproduces only under its own rule, e.g. speedup_ar_latest.json with `--kernel latest`)", ""]
    else:
        q = a.quality or F.default_quality()
        layers = F.parse_layers(a.layers)
        rows, info = F.independent((a.cells or "e44km:syn_quote:131072").split(","), layers, a.Bs, q, a.fit_quality,
                                   a.kernel, gammas, tenc, a.whatif_us, a.tenc, a.gen)
        meta["independent"] = info
        L += [f"- layers: {info['layers']}", f"- mix proxy (32-layer mean attn, {info['quality']}): {info['proxy']:.5f}", ""]
        L += F.fit_lines(info, gammas)
        if a.check_uniform:
            uni = F.uniform([F.SRC.load_cell(c) + (c,) for c in dict.fromkeys(r["cell"] for r in rows)],
                            [f"vqpkm_{a.check_uniform.lower()}b128kvL1+r128@w4"], a.Bs, a.kernel, gammas, tenc,
                            tenc_mode=a.tenc, gen=a.gen)
            g = F.gap_vs_uniform(rows, uni)
            meta["check_uniform"] = dict(template=a.check_uniform, **g)
            L += ["- check: " + F.gap_line(g, a.check_uniform), ""]
    meta["tier_counts"] = {t: sum(r["tier"] == t for r in rows) for t in SC.TIERS}
    meta["status_counts"] = {s: sum(r["status"] == s for r in rows) for s in sorted({r["status"] for r in rows})}
    L += [f"- kernel rule `{a.kernel}`: {M.KERNEL_RULES[a.kernel]}; γ ∈ {gammas}; t_enc (VQ) "
          + (f"{tenc} ms (--tenc cfg)" if a.tenc == "cfg" else "measured per (ctx, B) (--tenc measured)")
          + f"; composition mode `{a.mode}` (search_space default `{meta['composition_default']}`)",
          f"- t_enc note: {F.TENC_NOTE}.",
          f"- HBM column: e2e allocation with P = cell ctx, gen = {a.gen} (--gen), gmax = {max(gammas)}.",
          f"- rows: {len(rows)}; tiers {meta['tier_counts']}; status {meta['status_counts']}. `*` = best γ.", ""]
    L += SC.meta_lines(meta) + ["## Rows", ""] + SC.md_rows([r for r in rows if r["best"] or not a.best_only or r["tps"] is None])
    SC.write(a.out, meta, rows, L)


def _real(a):
    if a.what == "plan":
        path, cmd, notes = RL.plan(a.name, a.task, a.ctx, a.drafts, a.shapes, a.gammas, a.prefix, a.out_dir, a.force)
        print(f"wrote preset {path}\n\nH200 command (starfish, repo root; runs nothing now):\n  {cmd}\n")
        print("\n".join(f"- {n}" for n in notes))
        return
    rows, missing = RL.report(a.dir, a.fast)
    meta = SC.eval_meta()
    meta.update(tool="python -m specrq.eval real report", argv=sys.argv[1:], dir=SC.rel(a.dir),
                fast=a.fast and SC.rel(a.fast), missing=missing)
    SC.write(a.out, meta, rows, SC.space_warning_lines(meta) + RL.report_md(rows, missing, a.dir, a.fast) + [""] +
             SC.meta_lines(meta))


def _selftest(a):
    """framework checks, CPU only, < 1 min: uniform (--kernel latest) == speedup_ar_latest.json; independent all-P12 t_step
    == uniform P12 (tau / tok/s gap printed: proxy-fit error, not checked); HBM formula == e2e_vqb draft_theory and
    target theory where P + gen > ctx."""
    ok = True
    gam, tenc, _, _ = M.load_model_cfg()
    rows = F.uniform(F.resolve_cells("speedup_ar"), F.DEFAULT_DRAFTS, [1, 4], "latest", gam, tenc)
    c = F.compare_speedup_ar(rows, M.RR("E11", "fig", "speedup_ar_latest.json"))
    good = c["max_abs_diff"] == 0.0 and c["gamma_mismatch"] == 0 and not c["missing"]
    ok &= good
    print(f"{'PASS' if good else 'FAIL'} uniform --kernel latest vs speedup_ar_latest.json: n {c['n']}, max |Δ × AR| "
          f"{c['max_abs_diff']}, γ mismatches {c['gamma_mismatch']}, missing {len(c['missing'])}")
    q = F.default_quality()
    cells = F.SRC.e44km_cell_ids()
    ir, _ = F.independent(cells, ["P12"] * 32, [1, 2, 4, 8], q, None, M.DEFAULT_RULE, gam, tenc)
    ur = F.uniform([F.SRC.load_cell(x) + (x,) for x in cells], ["vqpkm_p12b128kvL1+r128@w4"], [1, 2, 4, 8],
                   M.DEFAULT_RULE, gam, tenc)
    g = F.gap_vs_uniform(ir, ur)
    good = g["n"] > 0 and g["t_step_max_abs_diff_ms"] == 0.0
    ok &= good
    print(f"{'PASS' if good else 'FAIL'} independent all-P12 t_step == uniform P12 (kernel `{M.DEFAULT_RULE}`): {g['n']} "
          f"rows, max |Δ| {g['t_step_max_abs_diff_ms']} ms")
    print("INFO " + F.gap_line(g, "P12"))
    cases = [("gov_e2e_h200_v2", "run_govh200e2_b1_g256_lbcite_govreport_ctx32768_B1.json"),
             ("gov_e2e_h200_v2", "run_govh200e2_b1_g512_lbcite_govreport_ctx32768_B1.json"),
             ("pg_e2e_h200", "run_pgh200_b8_g256_pg19md_ctx32768_B8.json")]
    for d, fn in cases:
        raw = M.RR("E11", d, "raw", fn)
        if not os.path.exists(raw):
            print(f"SKIP HBM check: {raw} missing")
            continue
        J = json.load(open(raw))
        m = F.SRC.E2E_RUN_RE.search(fn)
        B, gen, P = int(m["B"]), int(m["gen"]), J["prefill"]["P"]
        P = max(P) if isinstance(P, list) else P
        gmax = max(int(k.split(":")[1].split("@")[0]) for k in J["configs"] if k != "ar")
        for cfgn in ("vqph4o4b128kvL1+r128:3", "snapkv4096:3"):
            mem = J["configs"][cfgn]["mem"]
            hb = SC.gib(F.SRC.hbm_bytes(F.SRC.parse_draft(cfgn), P, gen, gmax, B))
            dr, th = hb["total"] - hb["target_kv"], mem["draft_theory"]["total_GiB"]
            tk = mem["theory"]["target_kv_bf16_GiB"]
            good = abs(dr - th) < 1e-9 and abs(hb["target_kv"] - tk) < 1e-9
            ok &= good
            print(f"{'PASS' if good else 'FAIL'} HBM formula vs e2e theory ({d} B{B} P {P} gen {gen} gmax {gmax}, "
                  f"P + gen {'>' if P + gen > int(m['ctx']) else '<='} ctx {m['ctx']}; {cfgn}): draft {dr:.9f} vs "
                  f"{th:.9f} GiB, target {hb['target_kv']:.6f} vs {tk:.6f} GiB")
    print("selftest", "PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m specrq.eval", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fast", help="modeled rows (composed / predicted)")
    f.add_argument("--mode", choices=["uniform", "independent", "joint"], default="uniform")
    f.add_argument("--cells", help="'speedup_ar' (default, uniform) | 'e44km' | comma list of ids "
                   "e44km:<task>:<ctx> / e44bench:<task>:<ctx> / e44scb:<task>:<ctx>:<part>")
    f.add_argument("--drafts", nargs="+", help="tau draft keys (uniform; default: the 4 speedup_ar drafts)")
    f.add_argument("--Bs", type=int, nargs="+", default=[1, 4])
    f.add_argument("--kernel", choices=list(M.KERNEL_RULES), default=M.DEFAULT_RULE,
                   help=f"kernel cost rule (default {M.DEFAULT_RULE}; reproducing speedup_ar_latest.json needs latest)")
    f.add_argument("--tenc", choices=["cfg", "measured"], default="cfg",
                   help="VQ t_enc: cfg = configs/defaults.toml model.tenc (stale, 3-19x the CUDA encoder); measured = "
                        "per-(ctx, B) median encode_s / rounds of the CUDA-encoder e2e runs (sources.TENC_DIRS)")
    f.add_argument("--gen", type=int, default=F.GEN_DEFAULT, help="generation length for the HBM column (P = cell ctx)")
    f.add_argument("--gammas", type=int, nargs="+")
    f.add_argument("--whatif_us", type=float, help="kernel us for templates without a measured cost (tier predicted)")
    f.add_argument("--snap_fi", action="store_true", help="SnapKV step with the FlashInfer best attention (speedup_ar --snap_fi)")
    f.add_argument("--scb_json")
    f.add_argument("--compare", help="speedup_ar json to reproduce (uniform), e.g. results/E11/fig/speedup_ar_latest.json")
    f.add_argument("--layers", default="P12", help="independent: 'P12' | 'P12*31,P0' | json list of 32 quality-json names")
    f.add_argument("--quality", help="per-layer attention errors (default results/E11/cb_axes/axes32.json, else "
                   "results/E10/vq_cbspace/quality_km32.json)")
    f.add_argument("--fit_quality", help="quality json for the fit x (default: --quality)")
    f.add_argument("--check_uniform", help="independent: compare with uniform <template> (measured τ), e.g. P12: t_step "
                   "must be equal; the τ / tok/s gap is the proxy-fit error")
    f.add_argument("--best_only", action="store_true", help="md: best γ rows only (json keeps all)")
    f.add_argument("--out", help="path prefix for .json / .md (default: md to stdout)")
    r = sub.add_parser("real", help="plan an H200 e2e run, or report finished runs (measured)")
    rs = r.add_subparsers(dest="what", required=True)
    p = rs.add_parser("plan")
    p.add_argument("--name", required=True, help="preset / tmux job name (also the e2e.out leaf)")
    p.add_argument("--task", default="lbcite_govreport")
    p.add_argument("--ctx", type=int, default=32768)
    p.add_argument("--drafts", nargs="+", default=["snapkv4096", "vqph4o4b128kvL1+r128"])
    p.add_argument("--shapes", nargs="+", default=["1:256", "4:256", "8:256"])
    p.add_argument("--gammas", type=int, nargs="+", default=[3, 4, 6])
    p.add_argument("--prefix")
    p.add_argument("--out_dir", help="where the preset toml goes (default configs/presets)")
    p.add_argument("--force", action="store_true")
    q = rs.add_parser("report")
    q.add_argument("--dir", required=True, help="raw dir with run_<prefix>_b<B>_g<gen>..._B<B>.json")
    q.add_argument("--fast", help="fast report json (uniform rows of the same cell) -> model error per row")
    q.add_argument("--out")
    sub.add_parser("selftest")
    a = ap.parse_args(argv)
    if a.cmd == "fast":
        _fast(a)
    elif a.cmd == "real":
        _real(a)
    else:
        _selftest(a)


if __name__ == "__main__":
    main()
