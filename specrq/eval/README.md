# specrq.eval: E11 throughput evaluation (framework)

Throughput is the final metric. Every row carries a **tier**:

- `predicted`: an input is a proxy τ, a static cost, a what-if µs or an [I] estimate (e.g. the `--snap_fi` SnapKV step).
- `composed`: measured τ + measured kernel / step constants, combined by the model (= `speedup_ar.py`).
- `measured`: a real e2e run.

Tiers, the assumptions A1–A3 and the stage list are defined in `configs/search_space.toml [evaluation]`. If that toml
does not load, the report header says **search_space.toml not loaded** and `meta.space_warning` gives the error.

| file | content |
|---|---|
| `model.py` | model core: `tok/s = B τ_γ / (γ t_step + verify(γ) + t_enc) × 1000`, best γ; step assembly from `results/E11/batch_grid`; kernel µs from `results/E11/c1l4` (rules `l4`, `l4best`, `AG2`, `latest`, `all`). Used by `experiments/53_template_select/{oracle_l4,speedup_ar,degeneracy}.py`. |
| `sources.py` | measured-τ cells (e44km + e44h4, e44bench, e44scb), draft-name parser (template, N, L, R), kernel / step applicability, KV formats, HBM bytes (e2e allocation), measured per-round encode time. |
| `fast.py` | `uniform` / `independent` modes (`joint` is not supported). |
| `real.py` | `plan` writes a preset toml and prints the H200 command. `report` reads raw e2e jsons, optionally with `--fast` for the model error. |
| `schema.py` | common row schema, tiers, md / json output. |

## Input data (results root)

The evaluator reads measured tables only: τ jsons, kernel times (`E11/c1l4`), the batch grid (`E11/batch_grid`), the e2e raw records (encode cost), SnapKV kernel times.
- It reads them from the results root: env `SPECRQ_RESULTS` if set, else `<repo>/results` (`model.RESULTS`; paths below are relative to it).
- To evaluate your own measurements, point `SPECRQ_RESULTS` at a directory with the same layout.
- The code imports nothing from `experiments/`.

## CLI (`python -m specrq.eval`, python ≥ 3.11, CPU only)

```bash
PY=/data/lsh/envs/nestvq_fi/bin/python
# uniform: reproduces speedup_ar.py --kernel latest (max |Δ × AR| printed); the reproduction needs --kernel latest
# (fast's default rule is `all`, which also uses l4b.json)
$PY -m specrq.eval fast --mode uniform --kernel latest --compare results/E11/fig/speedup_ar_latest.json --out /data/lsh/temp/x/u
# one cell, chosen drafts, B; --tenc measured = CUDA-encoder e2e t_enc per (ctx, B) instead of the cfg constant
$PY -m specrq.eval fast --cells e44bench:lbcite_govreport:32768 --drafts snapkv4096@w4 vqph4o4b128kvL1+r128@w4 --Bs 1 4 8 --out /data/lsh/temp/x/gov
$PY -m specrq.eval fast --cells e44bench:lbcite_govreport:32768 --drafts snapkv4096@w4 vqph4o4b128kvL1+r128@w4 --Bs 1 4 8 --tenc measured --out /data/lsh/temp/x/gov_m
# independent: per-layer templates (quality-json names), proxy τ (tier predicted)
$PY -m specrq.eval fast --mode independent --layers "P0,P12*31" --cells e44km:syn_quote:131072 --Bs 1 4 --check_uniform P12
# missing kernel (K/V split): 'kernel missing' unless a what-if µs is given
$PY -m specrq.eval fast --mode independent --layers KP15/VP13 --whatif_us 30
# real: preset + command (runs nothing), then the report of finished runs (+ model error vs a fast json)
$PY -m specrq.eval real plan --name e11kmgov --drafts snapkv4096 vqpkm_p12b128kvL1+r128 --shapes 1:256 4:256 --gammas 3 4
$PY -m specrq.eval real report --dir results/E11/gov_e2e_h200_v2/raw --fast /data/lsh/temp/x/gov.json --out /data/lsh/temp/x/gov_real
$PY -m specrq.eval selftest
```

Cell ids: `e44km:<task>:<ctx>`, `e44bench:<task>:<ctx>`, `e44scb:<task>:131072:<turns_ge2|turn1>`; `speedup_ar` = the
speedup_ar.py set, `e44km` = the 7 e44km cells. `--out` is a path prefix: it writes `<out>.json` (meta + all rows) and `<out>.md`.

## Model details

- **Kernel rules.** `latest` = min(l4, l4ax, l4px) and stays as `speedup_ar.py --kernel latest` uses it. `all` = min over
  l4, l4b, l4ax, l4px per key; it is the fast default. Today they differ only for R2 d8 K256 S2 (l4b is 2.7–4.8 % faster
  at 32k B4 / B8 and 128k B1–B8).
- **Draft keys.** `vqp<tag>b<N>kvL<S>+r<R>`: kernel costs are used only when the template is known, K = V, tables are not
  shared, N = 128 and S = the template's stage count; otherwise the row is `kernel missing` (or a `--whatif_us`
  prediction). Step constants (REST / WIN / snap_step) only apply to R = 128 and snapkv4096; otherwise
  `step constants missing`. Known trained tags: h4o1..h4o6 (d4 K256 1 stage) and pc_p12*; other h4* tags are not parsed.
- **t_enc.** `--tenc cfg` (default) uses `configs/defaults.toml model.tenc` = 0.41 ms. That constant is stale: the CUDA
  VQ encoder measured 0.022–0.12 ms per round in results/E11/gov_e2e_h200_v2 (32k B1–B8), so the constant is 3–19× the
  measured cost. `--tenc measured` uses the median of `encode_s / rounds` over all VQ configs, γ, gen and timed reps of
  the CUDA-encoder runs (`sources.TENC_DIRS`) per (ctx, B); other (ctx, B) give `tenc measured missing`. Provenance
  `prov.t_enc` says which was used.
- **`--snap_fi`.** SnapKV step with the fastest measured FlashInfer SnapKV-4096 attention; the swap is an [I] estimate,
  so these rows are tier `predicted`. A (ctx, B) without an FI measurement gives `snap_fi missing for (ctx, B)`
  (speedup_ar.py raises a KeyError there).
- **independent.** τ per γ comes from a ceil fit `γ + 1 − τ = A·attn^b` over the uniform k-means templates of the cell.
  - The fit's y values are curve.json τ; its x values are the 32-layer mean attention error from the quality json.
  - The fit is redone here on the quality json because curve.json's own `attn` values come from a different evaluation
    run and are about 1.33× smaller.
  - The proxy of a layer mix is the mean of the per-layer errors, built the same way as the curve.
  - The prediction is clipped to [1, γ + 1] and made non-decreasing in γ (cumulative max over γ; raw values in
    `prov.tau_raw`).
  - Per (cell, γ) the report records the fit x range, the in-sample residual (max |pred / τ − 1| over the fit points)
    and `extrapolated: true` with status `ok (τ proxy extrapolated)` when the mix proxy is outside the x range.
- **HBM.** Target bf16 KV + VQ codes (bits/8 per element) + block means (fp16 per 128-token block) + tables (fp16 + fp32
  encode copy + fp32 sd and μ/sd) + sink / cursor state, or SnapKV indices.
  - Token counts follow the e2e allocation: target T = ceil64(P + gen + 2 γ_max + 2), draft planes Tc = ceil128(T).
    Real rows use the run's P and gen; fast rows use P = cell ctx and gen = `--gen` (default 256), stated in `prov.hbm`.
  - It equals `e2e_vqb.py` `draft_theory` and `mem.theory.target_kv_bf16_GiB` exactly for all 122 parsed configs of the
    gov / gov_v2 / pg e2e raw jsons (selftest checks three runs, two with P + gen > ctx).
  - Drafts that are not parsed (kind other, unknown template) get `None` draft fields and total, status
    `hbm unknown (draft not parsed)`; real rows still show the measured `draft_theory` in `hbm_meas_GiB.draft`.

## Model error (`real report --fast`)

Per row: τ, round, round core (γ t_step + verify, excl. t_enc and other), t_step, verify, t_enc and tok/s errors, plus
the contribution of each round term (step, verify, t_enc, other = accept + host) to the round error in percentage points
of the fast round; the four contributions add up to the round error, so offsetting errors stay visible.

## Checks (`selftest`)

- uniform `--kernel latest` == `speedup_ar_latest.json` (max |Δ| 0).
- independent all-P12 `t_step` == uniform P12 (kernel `all`). The τ / tok/s gap to uniform P12 with measured τ is printed
  (INFO): it is the proxy-fit error and is not expected to be 0.
- HBM formula == e2e `draft_theory` and target theory (gov_v2 B1 g256, gov_v2 B1 g512, pg B8 g256).

Byte-identity of the three 53 scripts was checked at the refactor; the commands are in the docstring of each script.

The framework rules are in CLAUDE.md "Structure": specrq never imports experiments/.
