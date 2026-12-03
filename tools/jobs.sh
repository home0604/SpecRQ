#!/usr/bin/env bash
# List SpecRQ tmux jobs with status from their meta files.
# Log dir: $SPECRQ_DATA/logs if set, else configs/defaults.toml paths.logs (tools/cfg.py; python from cfg.py BOOT_PY).
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
_LOCALPY=$(for p in $(sed -n 's/^BOOT_PY = "\(.*\)"$/\1/p' "$REPO/tools/cfg.py"); do [[ -x $p ]] && { echo $p; break; }; done)
LOGDIR=${SPECRQ_DATA:+$SPECRQ_DATA/logs}
LOGDIR=${LOGDIR:-$(${SPECRQ_PY:-${_LOCALPY:-python3}} "$REPO/tools/cfg.py" --get paths.logs)}
for m in $(ls -t $LOGDIR/*.meta.json 2>/dev/null | head -${1:-15}); do
  python3 - "$m" <<'PY'
import json,sys,subprocess
m=json.load(open(sys.argv[1]))
alive=subprocess.run(["tmux","has-session","-t",m["session"]],capture_output=True).returncode==0
st="running" if "exit_code" not in m else f"exit={m['exit_code']}"
print(f"{m['name']:32s} {st:9s} tmux={'up' if alive else '--'}  gpu={m['gpus']:5s} start={m['start']} end={m.get('end','-')} commit={m['commit']}")
PY
done
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
