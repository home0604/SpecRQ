#!/usr/bin/env bash
# Launch a long job in a detached tmux session with a log and run metadata.
# Usage: tools/run_tmux.sh <name> <gpu-ids|none> <env> -- <command...>
#   name : short id, e.g. e2_qwen_c1_smoke  -> tmux session "sr-<name>"
#   gpus : CUDA_VISIBLE_DEVICES value (e.g. 0 or 0,1) or "none"; refuses GPUs with >2 GB in use
#   env  : conda env name (e.g. nestvq)
# Env: SPECRQ_DATA (default configs/defaults.toml paths.data; given: logs / temp / hf_cache under it, else paths.logs /
#      paths.temp / paths.hf_home), SPECRQ_CONDA_SH (default host.conda_sh),
#      SPECRQ_PY (python >= 3.11 that runs tools/cfg.py; default python3), SR_TMUX_PIN=0|1 (default on since 2026-12-01; config tmux.pin): run the
#      job as env OMP_NUM_THREADS=MKL_NUM_THREADS=host.omp_threads TOKENIZERS_PARALLELISM=false nice -n host.nice
#      taskset -c <CPUs of its GPUs in host.cpu_groups> (host profile of this machine; SR_HOST=<name> picks another).
#      Pin on (default): skipped when the command itself calls nice / taskset. SR_TMUX_PIN=0: the job runs exactly as before. The runner and meta record the config hash and host profile.
#      The caller's SR_* / SPECRQ_* / MARLIN_SRC / HF_DATASETS_OFFLINE are forwarded into the job (tmux drops the caller env).
# Files: $SPECRQ_DATA/logs/<name>.{log,meta.json,sh}. meta gets end/exit_code on finish.
# Monitor: tmux attach -t sr-<name> (while running) | tail -f <paths.logs>/<name>.log | tools/jobs.sh. The session closes itself when the job ends.
set -euo pipefail
[[ $# -ge 5 && "$4" == "--" ]] || { echo "usage: $0 <name> <gpus|none> <env> -- <cmd...>"; exit 2; }
NAME=$1; GPUS=$2; ENV=$3; shift 4
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
_LOCALPY=$(for p in $(sed -n 's/^BOOT_PY = "\(.*\)"$/\1/p' "$REPO/tools/cfg.py"); do [[ -x $p ]] && { echo $p; break; }; done)
PYCFG=${SPECRQ_PY:-${_LOCALPY:-python3}}  # local-disk python >= 3.11 first (NAS rule), else python3
CFGSH=$($PYCFG "$REPO/tools/cfg.py" --export paths --export host --export tmux --export _meta) \
  || { echo "tools/cfg.py failed (needs python >= 3.11: set SPECRQ_PY)"; exit 2; }
eval "$CFGSH"
DATA=${SPECRQ_DATA:-$PATHS_DATA}
if [[ -n ${SPECRQ_DATA:-} ]]; then LOGDIR=$DATA/logs; TEMP=$DATA/temp; HFH=$DATA/hf_cache  # SPECRQ_DATA wins, as before
else LOGDIR=$PATHS_LOGS; TEMP=$PATHS_TEMP; HFH=$PATHS_HF_HOME; fi
mkdir -p "$LOGDIR" "$TEMP/tmp"  # the job's TMPDIR (nvcc writes its temp files there; a new paths.data has none yet)
CONDA_SH=${SPECRQ_CONDA_SH:-$HOST_CONDA_SH}
SESS="sr-$NAME"; LOG="$LOGDIR/$NAME.log"; META="$LOGDIR/$NAME.meta.json"; RUNNER="$LOGDIR/$NAME.sh"
tmux has-session -t "=$SESS" 2>/dev/null && { echo "session $SESS already exists"; exit 1; }
[[ -e "$LOG" || -e "$META" ]] && { echo "$LOG exists; pick a new name"; exit 1; }
if [[ "$GPUS" != none ]]; then
  for g in ${GPUS//,/ }; do
    used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$g")
    (( used > 2000 )) && { echo "GPU $g busy (${used} MiB used); aborting"; exit 1; }
  done
fi
CMD=$(printf '%q ' "$@")
# tmux does not hand the caller's environment to the new session, so the config-selecting variables are forwarded into
# the runner (else the job would resolve another host profile / preset than this script did): SR_* (SR_HOST,
# SR_HOSTS_FILE, SR_PRESET, SR_<SECTION>_<KEY>), SPECRQ_* (e.g. SPECRQ_RESULTS), MARLIN_SRC, HF_DATASETS_OFFLINE.
# Appended to the runner's export line only when set (an empty caller env leaves the runner unchanged); SPECRQ_DATA is
# exported anyway and SR_TMUX_PIN is read by this script only.
FWD=""
for n in $(compgen -e | grep -E '^(SR_[A-Za-z0-9_]+|SPECRQ_[A-Za-z0-9_]+|MARLIN_SRC|HF_DATASETS_OFFLINE)$' | grep -vxE 'SPECRQ_DATA|SR_TMUX_PIN' | LC_ALL=C sort); do
  FWD+=" $n=$(printf '%q' "${!n}")"
done
PIN=""; CPUS=""
SELFPIN=0; [[ " $* " =~ [[:space:]](nice|taskset)[[:space:]] ]] && SELFPIN=1
if [[ $TMUX_PIN == 1 && $SELFPIN == 1 ]]; then
  echo "pin: the command already calls nice / taskset; not wrapping it again"
elif [[ $TMUX_PIN == 1 ]]; then
  [[ "$GPUS" != none ]] && CPUS=$($PYCFG "$REPO/tools/cfg.py" --cpuset "$GPUS")
  [[ -z $CPUS ]] && echo "pin: no CPU group for GPUs '$GPUS' in host profile '$_META_PROFILE'; nice only"
  PIN="env OMP_NUM_THREADS=$HOST_OMP_THREADS MKL_NUM_THREADS=$HOST_OMP_THREADS TOKENIZERS_PARALLELISM=false nice -n $HOST_NICE ${CPUS:+taskset -c $CPUS }"
fi
python3 - "$META" "$NAME" "$SESS" "$GPUS" "$ENV" "$CMD" "$REPO" "$CFG_HASH" "$_META_PROFILE" "$PIN" <<'PY'
import json,sys,datetime,subprocess,socket
meta,name,sess,gpus,env,cmd,repo,cfg_hash,profile,pin=sys.argv[1:]
g=lambda *a: subprocess.run(["git","-C",repo,*a],capture_output=True,text=True).stdout.strip()
json.dump({"name":name,"session":sess,"gpus":gpus,"env":env,"cmd":cmd,"commit":g("rev-parse","--short","HEAD") or None,
 "dirty_files":len(g("status","--porcelain").splitlines()),"host":socket.gethostname(),
 "start":datetime.datetime.now().isoformat(timespec="seconds"),"cfg_hash":cfg_hash,"host_profile":profile or None,
 "pin":pin or None},open(meta,"w"),indent=1)
PY
cat > "$RUNNER" <<RUN
#!/usr/bin/env bash
# cfg $CFG_HASH host profile $_META_PROFILE pin ${PIN:-off}
source $CONDA_SH
conda activate $ENV
cd $REPO
export HF_HOME=$HFH PYTHONUNBUFFERED=1 SPECRQ_DATA=$DATA$FWD
T=$TEMP; export TMPDIR=\$T/tmp TORCHINDUCTOR_CACHE_DIR=\$T/inductor_cache TRITON_CACHE_DIR=\$T/triton_cache TORCH_EXTENSIONS_DIR=\$T/torch_extensions PIP_CACHE_DIR=\$T/pip_cache XDG_CACHE_HOME=\$T/xdg_cache
$( [[ "$GPUS" != none ]] && echo "export CUDA_VISIBLE_DEVICES=$GPUS" )
${PIN}$CMD 2>&1 | tee -a $LOG
rc=\${PIPESTATUS[0]}
python3 -c "import json,datetime,sys;p='$META';m=json.load(open(p));m['end']=datetime.datetime.now().isoformat(timespec='seconds');m['exit_code']=int(sys.argv[1]);json.dump(m,open(p,'w'),indent=1)" \$rc
echo "[run_tmux] exit=\$rc" | tee -a $LOG
RUN
tmux new-session -d -s "$SESS" "bash $RUNNER"  # session closes when the job ends (log + meta keep the record; user rule 2026-11-30)
echo "started $SESS  log=$LOG"
