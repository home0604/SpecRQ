#!/usr/bin/env bash
# E11 e2e gov_report (H200, starfish, TP1, EMPTY GPU): first measured end-to-end speed-up of the reported VQ KV draft.
# Task: LongBench-Cite gov_report, ctx 32k (prompts_lbcite_govreport_ctx32768.json, 9 prompts, P 24.9k-32.4k; B rows =
# the first B prompts). One fresh process per shape (experiments/26_magicvq/e2e_vqb.py = e2e_real.py + the vqb draft).
# Configs (all drafts with the INT4 Marlin draft weights, = @w4 of the tau runs; the verify / AR target is bf16):
#   ar                                   bf16 target, full bf16 KV (same kernels / flags as the batch-grid e2e)
#   snapkv4096:<g>                       SnapKV-4096 (existing path)
#   vqph4o4b128kvL1+r128:<g>             NEW: d4 K256 1 stage 2 bit, post-RoPE K/V, 128-token block mean, trained h4o4,
#                                        16 sinks + 128 recent bf16; vqgen_l4 kernel (RG) with the H200 e11px best
#                                        schedule (e11ax AG2 + ACC16; FC 0 because the e2e combine merges the window)
#   vqpL2+r128@n10:6                     reference: the old VQ path (d8 K256 2 stages, p3 / vqmma kernel), REF=1
#   gamma in GAMMAS (default 3 4 6 for SnapKV and VQ; was 3 4 6 10 in the 2dcbddf run, best gamma was 3 everywhere).
# 2026-12 (encoder rework): the vqb prefill / per-round encode is the fused CUDA encoder (e2e_vqb VQB_ENC=cuda, default;
# csrc/vqb_enc.cu, built on first use into paths.vqb_build, ~2 min), and the attention plans are pinned per
# shape with a plan cache (VQB_PLAN_CACHE = $OUT/plans.json; the first process of a shape tunes, repeats reuse: fixes A50).
# Defaults now: PREFIX govh200e2, OUT <paths.results_h200>/e11gov2, shapes with a third B4 repeat, REF 0.
# Accounting as the batch-grid e2e (results/E11/batch_grid/README.md): all_active, gen 256, reps 3 (+ warm-up), soft rep
# check, MV_AR1=skip, flags best_fi + draft / verify stages 3. Shapes: B 1, 4 (twice: r1, r2), 8; then gen 512 at B 1, 4
# and 8 (GEN2=0 to skip). Each shape waits for an empty GPU (gpu_snap.py busy), co-tenants are snapshotted before / after
# and watched every 5 s during the run (a foreign process -> the shape is retried, up to 3 tries).
# Outputs: <paths.e2e_real>/run_govh200_b<B>_g<gen>[_r<k>]_lbcite_govreport_ctx32768_B<B>.json
#          (+ $OUT/<tag>.log, $OUT/cotenants.jsonl, $OUT/summary.{txt,json}).
# Launch (starfish, repo root):  tools/run_tmux.sh e11gov_e2e2 0 nestvq -- bash experiments/26_magicvq/run_e2e_govreport_h200.sh
# Config (2026-12, phase 1 of the config refactor): every default below lives in configs/defaults.toml [e2e] / [paths] /
#   [envs] / [host] / [kernel] (+ the host profile); PRESET=<name> applies configs/presets/<name>.toml (e11gov2 = these
#   defaults, e11pg = the PG-19 run of 24051e1 incl. per-B SKIP / GAMMAS). The env inputs below still work and win
#   (passed to tools/cfg.py as --set); SR_E2E_<KEY> env also works. The resolved config and its hash go to the log
#   ([cfg] lines) and, when not DRY, to $OUT/cfg_<hash>.json. CFGPY = the python that runs tools/cfg.py (first executable of tools/cfg.py BOOT_PY, else python3).
# Env (opt-in, defaults = gov_report as before): TASK (prompt file task, e.g. pg19md = the MagicDec PG-19 rows), PREFIX (run tag
#   prefix, default govh200e2), SKIP (first prompt row, e.g. 40 / 80 for the official MagicDec B8 / B16 rows).
# Env: SHAPES ("1:256 4:256:r1 4:256:r2 4:256:r3 8:256" + GEN2 shapes "1:512 4:512 8:512"), GAMMAS, REF (0), DRY (1 = print),
#      PY, OUT, VQB_KEY (default = e2e_vqb.KEYS[(9, 0)]), L4_JOBS (6), VQB_ENC (cuda | v2 | v1), PLAN_CACHE (1; 0 = tune
#      in every process as before).
set -uo pipefail
cd "$(git rev-parse --show-toplevel)" || exit 2
_LOCALPY=$(for p in $(sed -n 's/^BOOT_PY = "\(.*\)"$/\1/p' tools/cfg.py); do [[ -x $p ]] && { echo $p; break; }; done)
CFGPY=${CFGPY:-${_LOCALPY:-python3}}  # local-disk python >= 3.11 first (NAS rule), else python3
PRESET=${PRESET:-${SR_PRESET:-}}
# old env inputs -> config overrides (an input given wins; empty = not given, as the old ${X:-default})
SETS=()
for kv in e2e.task=TASK e2e.prefix=PREFIX e2e.skip=SKIP e2e.gammas=GAMMAS e2e.ref=REF envs.e2e_py=PY e2e.out=OUT \
          e2e.vqb_key=VQB_KEY kernel.encoder=VQB_ENC e2e.plan_cache=PLAN_CACHE e2e.plan_cache_file=VQB_PLAN_CACHE \
          host.compile_jobs=L4_JOBS e2e.marlin_tile=MV_MARLIN_TILE e2e.wait_max_s=WAIT_MAX_S e2e.gen2=GEN2; do
  v=${kv#*=}; [[ -n ${!v:-} ]] && SETS+=(--set "${kv%=*}=${!v}")
done
[[ -n ${SHAPES:-} ]] && SETS+=(--set "e2e.shapes=$SHAPES" --set e2e.gen2=0)  # given SHAPES: no gen-512 shapes (as before)
CFGA=(${PRESET:+--preset "$PRESET"} "${SETS[@]}")
CFGSH=$($CFGPY tools/cfg.py "${CFGA[@]}" --export e2e --export paths --export envs --export host --export kernel) \
  || { echo "[cfg] tools/cfg.py failed"; exit 2; }
eval "$CFGSH"
CFGH=$CFG_HASH
echo "[cfg] hash $CFGH preset ${PRESET:--} overrides ${SETS[*]:-none}"
echo "[cfg] $($CFGPY tools/cfg.py "${CFGA[@]}" --dump --compact)"
[[ -n $PRESET ]] && export SR_PRESET=$PRESET  # e2e_vqb.py / the summarizer resolve the same preset
PY=$ENVS_E2E_PY
OUT=$E2E_OUT; mkdir -p "$OUT"
E2E=$PATHS_E2E_REAL
TASK=$E2E_TASK
G=${CUDA_VISIBLE_DEVICES:?set by run_tmux}; [[ $G =~ ^[0-9]+$ ]] || { echo "one GPU only"; exit 2; }
SNAP="python3 experiments/58_cross_hw/gpu_snap.py"; CT=$OUT/cotenants.jsonl
for k in "${!E2E_ENV[@]}"; do export "$k=${E2E_ENV[$k]}"; done
export OMP_NUM_THREADS=$HOST_OMP_THREADS MKL_NUM_THREADS=$HOST_OMP_THREADS \
  MV_MARLIN_TILE=$E2E_MARLIN_TILE L4_JOBS=$HOST_COMPILE_JOBS \
  TMPDIR=${TMPDIR:-$PATHS_TMP} TORCH_EXTENSIONS_DIR=${TORCH_EXTENSIONS_DIR:-$PATHS_TORCH_EXT} \
  TRITON_CACHE_DIR=${TRITON_CACHE_DIR:-$PATHS_TRITON_CACHE}
export VQB_ENC=$KERNEL_ENCODER
[[ $E2E_PLAN_CACHE == 1 ]] && export VQB_PLAN_CACHE=$E2E_PLAN_CACHE_FILE
PREFIX=$E2E_PREFIX
unset MV_VQ_ATTN
# inputs present (and their sha256 recorded in the log): e2e.inputs
$CFGPY tools/cfg.py "${CFGA[@]}" --check e2e.inputs || exit 2
F="$E2E_FLAGS"
[[ -n $E2E_VQB_KEY ]] && F="$F --vqb_key $E2E_VQB_KEY"
cfgs() {  # configs for one gamma list
  local c=$E2E_CFG_BASE n g
  for n in $E2E_CFG_GAMMA; do for g in $1; do c="$c $n:$g"; done; done
  [[ $E2E_REF == 1 ]] && c="$c $E2E_CFG_REF"
  echo "$c"
}
CFGS=$(cfgs "$E2E_GAMMAS")
SH=$E2E_SHAPES
[[ $E2E_GEN2 == 1 ]] && SH="$SH $E2E_SHAPES_GEN2"
echo "[gov] $(hostname) $(git rev-parse --short HEAD) dirty=$(git status --porcelain | wc -l) $(date +%T) shapes: $SH"
echo "[gov] configs: $CFGS"
echo "[gov] VQB_ENC=$VQB_ENC VQB_PLAN_CACHE=${VQB_PLAN_CACHE:-} PREFIX=$PREFIX OUT=$OUT"
[[ ${DRY:-0} == 1 ]] || $CFGPY tools/cfg.py "${CFGA[@]}" --dump > "$OUT/cfg_$CFGH.json"

wait_empty() {
  local t0=$SECONDS
  while $SNAP busy "$G"; do
    (( (SECONDS - t0) % 600 < 60 )) && $SNAP snap "$CT" "$1" wait
    (( SECONDS - t0 > E2E_WAIT_MAX_S )) && { echo "[wait] GPU $G not empty"; return 1; }
    sleep 60
  done
}

for s in $SH; do
  IFS=: read -r B GEN REP <<< "$s"
  tag=${PREFIX}_b${B}_g${GEN}${REP:+_$REP}
  res=$E2E/run_${tag}_${TASK}_ctx${E2E_CTX}_B${B}.json
  [[ -f $res ]] && { echo "[skip $tag] $res exists"; continue; }
  SKIP=${E2E_SKIP_BY_B[$B]-$E2E_SKIP}  # per-B (preset) else e2e.skip
  C=$CFGS
  if [[ -n ${E2E_GAMMAS_BY_B[$B]+x} ]]; then C=$(cfgs "${E2E_GAMMAS_BY_B[$B]}"); echo "[gov] $tag configs: $C"; fi
  cmd=($PY -m torch.distributed.run --standalone --nproc_per_node $E2E_NPROC $E2E_SCRIPT --reps $E2E_REPS
       --accounting $E2E_ACCOUNTING --gen $GEN $F --task $TASK --ctx $E2E_CTX --B $B --tag $tag ${SKIP:+--skip $SKIP}
       --configs $C)
  [[ ${DRY:-0} == 1 ]] && { echo "${cmd[*]}"; continue; }
  for ((k = 1; k <= E2E_TRIES; k++)); do
    wait_empty "$tag" || exit 1
    $SNAP snap "$CT" "$tag" start
    rm -f "$OUT/$tag.foreign"
    echo "[run $tag try $k $(date +%T)]"
    setsid timeout $E2E_TIMEOUT_S "${cmd[@]}" > "$OUT/$tag.log" 2>&1 &
    pid=$!
    $SNAP watch "$G" $pid "$OUT/$tag.foreign" &
    wpid=$!
    wait $pid; rc=$?; wait $wpid
    $SNAP snap "$CT" "$tag" end
    echo "[rc $tag] $rc $(date +%T)"; grep -E "^\S+ \[(ar|snap|vqp)" "$OUT/$tag.log" | tail -n 12
    if [[ -s $OUT/$tag.foreign ]]; then
      echo "[cotenant $tag] $(head -c 300 "$OUT/$tag.foreign")"
      [[ -f $res ]] && mv "$res" "$OUT/$(basename "$res").cotenant$k"
      mv "$OUT/$tag.foreign" "$OUT/$tag.foreign$k"; mv "$OUT/$tag.log" "$OUT/$tag.log.cotenant$k"
      continue
    fi
    [[ -f $res ]] && cp "$res" "$OUT/"
    break
  done
done
[[ ${DRY:-0} == 1 ]] && exit 0
$SNAP snap "$CT" all end
$PY experiments/26_magicvq/e2e_govreport_summarize.py --dir $E2E --prefix $PREFIX --task $TASK --ctx $E2E_CTX --json $OUT/summary.json | tee $OUT/summary.txt
if [[ $E2E_CHECK_TAU == none ]]; then
  echo "[check] skipped: e2e.check_tau = none (no tau reference for task $TASK)"
else
  for f in $E2E/run_${PREFIX}_b*_g*_${TASK}_ctx${E2E_CTX}_B*.json; do
    $PY experiments/26_magicvq/e2e_vqb_check.py --run "$f" --tau "$E2E_CHECK_TAU" --json "$OUT/check_$(basename "$f")" > "$OUT/check_$(basename "$f" .json).txt" 2>&1
  done
fi
echo "[done $(date +%T)]"
