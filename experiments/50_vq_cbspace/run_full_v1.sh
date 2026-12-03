#!/bin/bash
# E11 C1 kernel search, protocol full_v1 (full_v1.py docstring; configs/search_space.toml [search_protocol.full_v1]).
# Order (a partial run is still useful; the report is re-rendered after every step):
#   s1 -> s2 -> s3 -> s4 (all templates, 128k B4) -> confirm x2 (8 workloads, fresh processes) -> cross x2 -> rand (LAST;
#   RAND_DEADLINE='YYYY-mm-dd HH:MM' stops it between rounds; the report marks it partial)
# Resume: re-running skips every instance already in $O/*.jsonl (plans are fixed at the first start); a step whose
# process dies is retried (TRIES), the instance it died in is recorded as failed (crash marker).
# Launch (starfish, empty H200):
#   tools/run_tmux.sh e11fv1 0 nestvq -- bash experiments/50_vq_cbspace/run_full_v1.sh
# Env (tmux does not inherit the caller's environment: put overrides on the command, e.g.
#   tools/run_tmux.sh fv1s 5 nestvq -- env ARCH=8.9 O=<paths.temp>/x/raw X="--wl 16384:2" bash experiments/50_vq_cbspace/run_full_v1.sh):
#      WT (repo), O (raw dir, default $WT/results/E11/c1l5/raw), ARCH (9.0), STEPS, X (extra full_v1.py args, smoke),
#      L4_JOBS (parallel nvcc, default 6), CUDA_HOME (default /usr/local/cuda-12.9, else paths.cuda_local),
#      COT_WAIT (s to wait for co-tenants to leave at a step boundary, default 600), RAND_DEADLINE, TRIES (3 runs without new rows),
#      FI (python with torch, default envs.torch_py), PYR (python >= 3.11 with matplotlib for the report, default python3), MD (report md),
#      CFGPY (python >= 3.11 that runs tools/cfg.py; default the first executable of tools/cfg.py BOOT_PY, else python3)
# Paths: configs/defaults.toml [paths] / [envs] via tools/cfg.py (TMPDIR / TORCH_EXTENSIONS_DIR / TRITON_CACHE_DIR defaults =
#      paths.tmp / paths.torch_ext / paths.triton_cache; the caller's values win).
WT=${WT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}
_LOCALPY=$(for p in $(sed -n 's/^BOOT_PY = "\(.*\)"$/\1/p' $WT/tools/cfg.py); do [[ -x $p ]] && { echo $p; break; }; done)
CFGSH=$(${CFGPY:-${_LOCALPY:-python3}} $WT/tools/cfg.py --export paths --export envs) || { echo "[fv1] tools/cfg.py failed"; exit 2; }
eval "$CFGSH"
cd $WT/experiments/50_vq_cbspace
FI=${FI:-$ENVS_TORCH_PY}
PYR=${PYR:-python3}
O=${O:-$WT/results/E11/c1l5/raw}; mkdir -p $O
MD=${MD:-$(dirname $O)/full_v1.md}
ARCH=${ARCH:-9.0}
STEPS=${STEPS:-"s1 s2 s3 s4 confirm cross rand"}
TRIES=${TRIES:-3}
COT_WAIT=${COT_WAIT:-600}
if [[ -z $CUDA_HOME ]]; then
  if [[ -x /usr/local/cuda-12.9/bin/nvcc ]]; then CUDA_HOME=/usr/local/cuda-12.9; else CUDA_HOME=$PATHS_CUDA_LOCAL; fi
fi
case $CUDA_HOME in /hai/*) echo "[fv1] CUDA_HOME on the NAS ($CUDA_HOME): refused (compile pools must use a local toolchain)"; exit 2;; esac
export CUDA_HOME L4_JOBS=${L4_JOBS:-6} PYTHONUNBUFFERED=1 TMPDIR=${TMPDIR:-$PATHS_TMP}
export TORCH_EXTENSIONS_DIR=${TORCH_EXTENSIONS_DIR:-$PATHS_TORCH_EXT} TRITON_CACHE_DIR=${TRITON_CACHE_DIR:-$PATHS_TRITON_CACHE}
(( L4_JOBS > 6 )) && { echo "[fv1] L4_JOBS $L4_JOBS > 6: capped"; export L4_JOBS=6; }
apps() { nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader ${CUDA_VISIBLE_DEVICES:+-i ${CUDA_VISIBLE_DEVICES%%,*}} 2>/dev/null | tr '\n' ' '; }
cot() {  # co-tenants at a step boundary (no process of ours runs then): wait up to COT_WAIT s, then go on and log it
  local t=0 a; a=$(apps)
  while [[ -n ${a// /} && $t -lt $COT_WAIT ]]; do echo "[fv1] co-tenants $1: $a (waiting)"; sleep 30; t=$((t + 30)); a=$(apps); done
  echo "[fv1] co-tenants $1: ${a:-none}$([[ -n ${a// /} ]] && echo ' (PROCEEDING WITH CO-TENANTS)') | D-state procs of $USER: $(ps -eo stat,user | awk -v u=$USER '$1 ~ /^D/ && $2 == u' | wc -l)"
}
nrows() { cat $O/*.jsonl 2>/dev/null | wc -l; }
step() {  # step <label> <full_v1.py args...>: rerun after a failure while rows are still being added (resume skips
  # finished instances; a sticky CUDA error exits 3 after recording its instance); stop after TRIES runs without progress
  local lab=$1 rc=1 i=0 stuck=0 n0; shift
  while (( stuck < TRIES )); do
    i=$((i + 1)); n0=$(nrows)
    $FI full_v1.py --arch $ARCH --outdir $O "$@" $X >> $O/$lab.log 2>&1; rc=$?
    echo "[rc $lab try $i] $rc $(date +%T) rows $n0 -> $(nrows)"
    [[ $rc == 0 ]] && break
    tail -3 $O/$lab.log
    if (( $(nrows) > n0 )); then stuck=0; else stuck=$((stuck + 1)); fi
  done
  return $rc
}
report() { $PYR full_v1_report.py --raw $O --md $MD > $O/report.log 2>&1; echo "[rc report] $? $(date +%T)"; }
has() { [[ " $STEPS " == *" $1 "* ]]; }
echo "[fv1] ==== $(date '+%F %T') host $(hostname) $(git -C $WT rev-parse --short HEAD) dirty=$(git -C $WT status --porcelain | wc -l) arch $ARCH CUDA_HOME $CUDA_HOME L4_JOBS $L4_JOBS O $O X '$X'"
for s in s1 s2 s3 s4; do
  has $s || continue
  cot "before $s"; step $s --stage $s; report
done
if has confirm; then
  for r in 1 2; do cot "before confirm$r"; step confirm$r --stage confirm --run $r; done; report
fi
if has cross; then
  for r in 1 2; do cot "before cross$r"; step cross$r --stage cross --run $r; done; report
fi
if has rand; then
  cot "before rand"; step rand --stage rand ${RAND_DEADLINE:+--deadline "$RAND_DEADLINE"}; report
fi
cot end; echo "[fv1] end $(date '+%F %T')"
