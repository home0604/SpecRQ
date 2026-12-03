#!/usr/bin/env bash
# Collect the SMALL inputs a fresh clone of the share snapshot needs into one directory + tarball (no model, no INT4
# weights, no activation dumps: README "설치" / "평가" / "Codebook 학습" give the commands that recreate those).
# The bundle mirrors the [paths] layout under paths.data, so on the new machine `tar -xf <tar> -C <paths.data>` puts
# every file where configs/defaults.toml expects it:
#   results_accept/magicvq/cb/                codebooks (paths.cb_dir = <outroot>/cb)
#   results_accept/magicvq/e2e_real/          e2e / tau prompt files (paths.e2e_real; bmu_tau 'e2e:<name>' tasks)
#   results_accept/magicvq/e2e_real/scbench/  SCBench multi-turn prompt files (lb_tau --multiturn)
#   datasets/longbench/data/gov_report.jsonl  raw LongBench gov_report (lb_tau --tasks gov_report)
#   ckpts/magicvq_v10/seqs_T8192.pt           token sequences of the e2e codebook fine-tune (paths.rqd_seqs)
#   results_tables/                           measured tables that `python -m specrq.eval selftest` reads
#                                             (point SPECRQ_RESULTS at it)
#   MANIFEST.sha256                           sha256 of every file (relative paths)
# Usage: tools/share_bundle.sh [OUT_DIR]   (default <paths.data>/share; writes OUT_DIR/specrq_bundle/ and
#        OUT_DIR/specrq_bundle.tar). Source paths come from tools/cfg.py on this machine; results tables from
#        SPECRQ_RESULTS (default <repo>/results). Reads only; refuses to overwrite an existing bundle dir.
set -euo pipefail
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd); cd "$REPO"
_LOCALPY=$(for p in $(sed -n 's/^BOOT_PY = "\(.*\)"$/\1/p' tools/cfg.py); do [[ -x $p ]] && { echo $p; break; }; done)
PY=${SPECRQ_PY:-${_LOCALPY:-python3}}
eval "$($PY tools/cfg.py --export paths)"
OUTD=${1:-$PATHS_DATA/share}
B=$OUTD/specrq_bundle
RES=${SPECRQ_RESULTS:-$REPO/results}
[[ -e $B ]] && { echo "$B exists; remove it or give another OUT_DIR"; exit 1; }
mkdir -p "$B"

CB=(cb_km_p0 cb_km_p6 cb_km_p13 cb_km_p12 cb_km_r2 cb_km_p7 cb_km_p11  # k-means templates (E44 / e11 bench)
    cb_h4o4                                                          # reported trained d4 K256 codebook (vqph4o4...)
    cb_d8K256x2_post_cn_greedy                                       # e2e_real.py --cbfile default (loaded every run)
    cb_d8K256x2_post_cn_e2enkl_w10)                                  # paths.cb_e2e (preset --cbx n10, tau selftests)
E2E=(prompts_pg19_ctx8192.json prompts_ctx8192.meta.json             # quick start (8k)
     prompts_lbcite_govreport_ctx32768.json prompts_lbcite_govreport_ctx32768.meta.json   # PRESET=e11gov2
     prompts_pg19md_ctx32768.json                                    # PRESET=e11pg (MagicDec PG-19 rows)
     prompts_pg19_ctx32768.json)
SCB=()
for t in kv_ctx131072 repoqa_and_kv_ctx65536 summary_ctx131072 summary_with_needles_ctx131072 choice_eng_ctx131072 \
         qa_eng_ctx131072 prefix_suffix_ctx131072 vt_ctx131072; do
  SCB+=(prompts_scb_$t.json prompts_scb_$t.meta.json)
done
# measured tables read by `python -m specrq.eval selftest` (traced 2026-12-03 with a Python open() audit hook)
TABLES=(E11/batch_grid/batch_grid.json E11/c1l4/l4ax.json E11/c1l4/l4b.json E11/c1l4/l4.json E11/c1l4/l4px.json
  E11/cb_axes/axes32.json E11/e44bench/tau.json E11/fig/speedup_ar_latest.json E11/tau_pred/curve.json
  E11/gov_e2e_h200_v2/raw/run_govh200e2_b1_g256_lbcite_govreport_ctx32768_B1.json
  E11/gov_e2e_h200_v2/raw/run_govh200e2_b1_g512_lbcite_govreport_ctx32768_B1.json
  E11/pg_e2e_h200/raw/run_pgh200_b8_g256_pg19md_ctx32768_B8.json)
for t in choice_eng kv prefix_suffix qa_eng summary summary_with_needles vt; do
  TABLES+=(E11/e44scb/raw/tau_e11scb_mt_scb_${t}_ctx131072.json)
done
for c in e2e_pg19_ctx131072 e2e_syn_quote_ctx131072; do TABLES+=(E11/h4_tau/raw/tau_e44h4b_$c.json); done
for c in e2e_pg19_ctx131072 e2e_ruler_cwe_ctx131072 e2e_ruler_niah_multikey_3_ctx131072 e2e_ruler_niah_multikey_3_ctx32768 \
         e2e_ruler_qa_1_ctx131072 e2e_syn_quote_ctx131072 e2e_syn_quote_ctx32768; do
  TABLES+=(E11/h4_tau/raw/tau_e44h4_$c.json E7/vq_pos/tau_json/tau_e44km_$c.json)
done

cp1() {  # cp1 <src> <dst relative to B>
  [[ -f $1 ]] || { echo "[missing] $1"; exit 2; }
  mkdir -p "$B/$(dirname "$2")"; cp -p "$1" "$B/$2"
}
for c in "${CB[@]}"; do cp1 "$PATHS_CB_DIR/$c.pt" "results_accept/magicvq/cb/$c.pt"; done
cp1 "$PATHS_CB_DIR/cb_train_h4o4.json" results_accept/magicvq/cb/cb_train_h4o4.json   # training record of cb_h4o4 (args)
for f in "${E2E[@]}"; do cp1 "$PATHS_E2E_REAL/$f" "results_accept/magicvq/e2e_real/$f"; done
for f in "${SCB[@]}"; do cp1 "$PATHS_E2E_REAL/scbench/$f" "results_accept/magicvq/e2e_real/scbench/$f"; done
cp1 "$PATHS_LONGBENCH/gov_report.jsonl" datasets/longbench/data/gov_report.jsonl
cp1 "$PATHS_RQD_SEQS/seqs_T8192.pt" ckpts/magicvq_v10/seqs_T8192.pt
for f in "${TABLES[@]}"; do cp1 "$RES/$f" "results_tables/$f"; done

(cd "$B" && find . -type f ! -name MANIFEST.sha256 | LC_ALL=C sort | sed 's|^\./||' | xargs sha256sum > MANIFEST.sha256)
cat > "$B/BUNDLE_INFO.txt" <<EOF
SpecRQ share bundle, made $(date -Iseconds) on $(hostname) from repo commit $(git rev-parse --short HEAD)
Extract into the new machine's paths.data:  tar -xf specrq_bundle.tar -C <paths.data>
Then: export SPECRQ_RESULTS=<paths.data>/results_tables   (python -m specrq.eval selftest)
Check: (cd <paths.data> && sha256sum -c MANIFEST.sha256)
EOF
tar -cf "$OUTD/specrq_bundle.tar" -C "$B" .
echo "[bundle] $(find "$B" -type f | wc -l) files, $(du -sh "$B" | cut -f1) in $B"
echo "[bundle] tar $(du -sh "$OUTD/specrq_bundle.tar" | cut -f1) $OUTD/specrq_bundle.tar"
du -sh "$B"/results_accept/magicvq/cb "$B"/results_accept/magicvq/e2e_real "$B"/datasets "$B"/ckpts "$B"/results_tables
