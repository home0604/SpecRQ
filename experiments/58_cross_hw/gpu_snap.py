"""E11 xhw: GPU occupancy snapshot / co-tenant gate (system python, no torch).

  gpu_snap.py snap <jsonl> <tag> <phase>     append {tag, phase, time, gpus[index, uuid, mem, util], apps[pid, user, mem, gpu]}
  gpu_snap.py busy <gpu index> [mine_pid]    exit 0 if the GPU has a compute app other than mine_pid or > 2000 MiB used
  gpu_snap.py watch <gpu index> <pid> <out>  every 5 s until <pid> exits: append foreign compute apps on the GPU to <out>
"""
import datetime
import json
import os
import subprocess
import sys
import time


def q(args):
    return [[x.strip() for x in ln.split(",")] for ln in
            subprocess.run(["nvidia-smi", *args, "--format=csv,noheader,nounits"], capture_output=True,
                           text=True).stdout.strip().splitlines() if ln.strip()]


def user(pid):
    try:
        return subprocess.run(["ps", "-o", "user=", "-p", str(pid)], capture_output=True, text=True).stdout.strip() or "?"
    except Exception:
        return "?"


def state():
    gpus = [dict(index=int(i), uuid=u, mem_mib=int(m), util=int(ut)) for i, u, m, ut in
            q(["--query-gpu=index,uuid,memory.used,utilization.gpu"])]
    idx = {g["uuid"]: g["index"] for g in gpus}
    apps = [dict(pid=int(p), user=user(p), mem_mib=int(m), gpu=idx.get(u)) for p, m, u in
            q(["--query-compute-apps=pid,used_memory,gpu_uuid"])]
    return gpus, apps


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "snap":
        gpus, apps = state()
        rec = dict(tag=sys.argv[3], phase=sys.argv[4], time=datetime.datetime.now().isoformat(timespec="seconds"),
                   gpus=gpus, apps=apps)
        with open(sys.argv[2], "a") as f:
            f.write(json.dumps(rec) + "\n")
        print(f"[snap {rec['tag']} {rec['phase']} {rec['time']}] " +
              " ".join(f"g{g['index']}:{g['mem_mib']}M/{g['util']}%" for g in gpus) + " | apps " +
              " ".join(f"{a['pid']}({a['user']},g{a['gpu']},{a['mem_mib']}M)" for a in apps), flush=True)
    elif cmd == "busy":
        g = int(sys.argv[2])
        mine = int(sys.argv[3]) if len(sys.argv) > 3 else -1
        gpus, apps = state()
        mem = next(x["mem_mib"] for x in gpus if x["index"] == g)
        other = [a for a in apps if a["gpu"] == g and a["pid"] != mine]
        sys.exit(0 if (other or mem > 2000) else 1)
    elif cmd == "watch":
        g, pid, out = int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
        tree = {str(pid)}  # every descendant of <pid> ever seen (ppid chain, cumulative): torchrun starts its workers in a
        # new session (start_new_session=True), so a process-group test misses them; a pid of ours that exits between
        # the scan and the nvidia-smi query is still recognised as ours

        def scan():
            pp = {}
            for ln in subprocess.run(["ps", "-e", "-o", "pid=,ppid="], capture_output=True, text=True).stdout.splitlines():
                x = ln.split()
                if len(x) == 2:
                    pp.setdefault(x[1], []).append(x[0])
            st, seen = [str(pid)], set()
            while st:
                q_ = st.pop()
                if q_ not in seen:
                    seen.add(q_)
                    st += pp.get(q_, [])
            return seen
        while os.path.exists(f"/proc/{pid}"):
            tree |= scan()
            _, apps = state()
            tree |= scan()
            other = [a for a in apps if a["gpu"] == g and str(a["pid"]) not in tree]
            if other:
                with open(out, "a") as f:
                    f.write(json.dumps(dict(time=datetime.datetime.now().isoformat(timespec="seconds"), apps=other)) + "\n")
            time.sleep(5)
