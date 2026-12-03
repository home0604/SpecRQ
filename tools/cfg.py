"""SpecRQ run config loader (configs/defaults.toml; usage notes at the top of that file).

Resolution, later wins: defaults -> [hosts.<host>] (socket.gethostname(), or env SR_HOST; host blocks come from
configs/defaults.toml plus the optional local file configs/hosts.local.toml or env SR_HOSTS_FILE, see
configs/hosts.example.toml) -> configs/presets/<preset>.toml
(argument, else env SR_PRESET) -> env SR_<SECTION>_<KEY> -> overrides "section.key=value". ${section.key} and ${REPO}
in strings are expanded after the merge. The result carries "_meta" (host, profile, preset, sources); cfg_hash() hashes
everything else (canonical JSON, sha256, 12 hex).

API:  load(preset=None, overrides=(), host=None) -> dict;  cfg_hash(c) -> str;  get(c, "section.key");  cpuset(c, gpus)
CLI:  python tools/cfg.py [--preset P] [--set s.k=v ...] [--host H]
        --get s.k | --export s[.sub] [--export ...] | --check [s.k] | --dump [--compact] | --hash | --cpuset GPUS
      --export prints bash assignments <SEC>_<KEY>=... (tables -> declare -A), then CFG_HASH=<hash>.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import re
import shlex
import socket
import sys
from pathlib import Path

# Bootstrap fallback, the one documented path literal outside configs/defaults.toml: shell runners need a python >= 3.11
# before they can run this file, so they read this line with sed and take the first executable entry (local-disk
# interpreters first: NAS rule), else python3. Keep it one line in this exact form; it mirrors envs.torch_py.
BOOT_PY = "/data/lsh/envs/nestvq_fi/bin/python /data/lsh/envs/nestvq/bin/python"

try:
    import tomllib
except ModuleNotFoundError:  # python < 3.11
    try:
        import tomli as tomllib
    except ModuleNotFoundError:
        sys.exit(f"tools/cfg.py needs python >= 3.11 (tomllib) or tomli; e.g. SPECRQ_PY={BOOT_PY.split()[0]}")

REPO = Path(__file__).resolve().parents[1]
CONF = REPO / "configs"
_REF = re.compile(r"\$\{([A-Za-z0-9_.]+)\}")


def _read(p):
    with open(p, "rb") as f:
        return tomllib.load(f)


def _merge(base, over, where, strict=True):
    """deep-merge over into base (in place); unknown keys are an error unless the base table is empty"""
    for k, v in over.items():
        if k not in base:
            if strict and base:
                raise KeyError(f"{where}: unknown key {k!r} (not in configs/defaults.toml)")
            base[k] = copy.deepcopy(v)
        elif isinstance(base[k], dict) and isinstance(v, dict):
            _merge(base[k], v, f"{where}.{k}", strict=bool(base[k]))
        else:
            base[k] = copy.deepcopy(v)


def _leaves(d, pre=()):
    for k, v in d.items():
        if isinstance(v, dict) and v:
            yield from _leaves(v, pre + (k,))
        else:
            yield pre + (k,), v


def _coerce(old, s, name):
    """string s -> the type of the default value old"""
    if isinstance(old, bool):
        if s.lower() in ("1", "true", "yes", "on"):
            return True
        if s.lower() in ("0", "false", "no", "off", ""):
            return False
        raise ValueError(f"{name}: {s!r} is not a bool")
    if isinstance(old, int):
        return int(s)
    if isinstance(old, float):
        return float(s)
    if isinstance(old, (list, dict)):
        st = s.strip()
        if (isinstance(old, list) and st.startswith("[")) or (isinstance(old, dict) and st.startswith("{")):
            return tomllib.loads(f"x = {st}")["x"]
        if isinstance(old, dict):
            raise ValueError(f"{name}: give a TOML inline table, got {s!r}")
        el = old[0] if old else ""
        return [_coerce(el, x, name) for x in st.split()]
    return s


def _set(c, path, s, src):
    d = c
    for k in path[:-1]:
        if not isinstance(d.get(k), dict):
            raise KeyError(f"{src}: unknown section {'.'.join(path[:-1])!r}")
        d = d[k]
    if path[-1] not in d and d:
        raise KeyError(f"{src}: unknown key {'.'.join(path)!r}")
    d[path[-1]] = _coerce(d.get(path[-1], ""), s, ".".join(path))


def _expand(c):
    def look(ref):
        if ref == "REPO":
            return str(REPO)
        d = c
        for k in ref.split("."):
            d = d[k]
        if isinstance(d, (dict, list)):
            raise ValueError(f"${{{ref}}} is not a scalar")
        return str(d)

    def ex(v):
        if isinstance(v, str):
            return _REF.sub(lambda m: look(m.group(1)), v)
        if isinstance(v, list):
            return [ex(x) for x in v]
        if isinstance(v, dict):
            return {k: ex(x) for k, x in v.items()}
        return v
    for _ in range(10):
        n = {k: ex(v) for k, v in c.items()}
        if n == c:
            return c
        c = n
    raise ValueError("unresolved ${...} references (cycle?)")


def hosts_file():
    """optional local host profiles: env SR_HOSTS_FILE, else configs/hosts.local.toml if it exists (git-ignored; a new
    machine copies configs/hosts.example.toml there). None if neither."""
    p = os.environ.get("SR_HOSTS_FILE") or None
    if p:
        return Path(p)
    p = CONF / "hosts.local.toml"
    return p if p.is_file() else None


def load(preset=None, overrides=(), host=None):
    c = _read(CONF / "defaults.toml")
    hosts = c.pop("hosts", {})
    hf = hosts_file()
    if hf is not None:  # [hosts.<name>] blocks of the local file; a name that is also in defaults.toml replaces it
        hosts.update(_read(hf).get("hosts", {}))
    host = host or os.environ.get("SR_HOST") or socket.gethostname().split(".")[0]
    srcs = ["configs/defaults.toml"]
    if host in hosts:
        _merge(c, hosts[host], f"hosts.{host}")
        srcs.append(f"hosts.{host}" + (f" ({hf})" if hf is not None and host in _read(hf).get("hosts", {}) else ""))
    preset = preset or os.environ.get("SR_PRESET") or None
    if preset:
        p = Path(preset) if preset.endswith(".toml") else CONF / "presets" / f"{preset}.toml"
        _merge(c, _read(p), str(p))
        srcs.append(str(p.relative_to(REPO)) if p.resolve().is_relative_to(REPO) else str(p))
    env = []
    for path, _ in list(_leaves(c)):
        name = "SR_" + "_".join(path).upper()
        if name in os.environ:
            _set(c, path, os.environ[name], name)
            env.append(f"{name}={os.environ[name]}")
    for o in overrides:
        k, sep, v = o.partition("=")
        if not sep:
            raise ValueError(f"override {o!r}: want section.key=value")
        _set(c, tuple(k.strip().split(".")), v, f"--set {k}")
    c = _expand(c)
    c["_meta"] = {"host": socket.gethostname(), "profile": host if host in hosts else None, "preset": preset,
                  "sources": srcs, "env": env, "overrides": list(overrides), "repo": str(REPO)}
    return c


def cfg_hash(c):
    body = {k: v for k, v in c.items() if k != "_meta"}
    return hashlib.sha256(json.dumps(body, sort_keys=True, separators=(",", ":")).encode()).hexdigest()[:12]


def get(c, key):
    d = c
    for k in key.split("."):
        d = d[k]
    return d


def cpuset(c, gpus):
    """taskset CPU list of the host.cpu_groups that contain any of gpus ('0,1' / [0, 1]); '' if none match"""
    if isinstance(gpus, str):
        gpus = [int(g) for g in gpus.replace(",", " ").split() if g.isdigit()]
    out = []
    for g in c["host"]["cpu_groups"]:
        if set(g["gpus"]) & set(gpus) and g["cpus"] not in out:
            out.append(g["cpus"])
    return ",".join(out)


def _sh(v):
    if v is None:
        return ""
    if isinstance(v, bool):
        return "1" if v else "0"
    if isinstance(v, list):
        return " ".join(json.dumps(x) if isinstance(x, (dict, list)) else _sh(x) for x in v)
    if isinstance(v, dict):
        return json.dumps(v)
    return str(v)


def export(c, sec):
    """bash assignments of one section: <SEC>_<KEY>=value; lists space-joined; tables of the section -> assoc arrays
    (declare -A <SEC>_<KEY>=([k]=v ...)); the section itself is a table of scalars -> also its keys"""
    pre = sec.replace(".", "_").upper()
    lines = []
    for k, v in get(c, sec).items():
        name = re.sub(r"\W", "_", f"{pre}_{k}".upper())
        if isinstance(v, dict):
            body = " ".join(f"[{shlex.quote(str(kk))}]={shlex.quote(_sh(vv))}" for kk, vv in v.items())
            lines.append(f"declare -A {name}=({body})")
        else:
            lines.append(f"{name}={shlex.quote(_sh(v))}")
    return "\n".join(lines)


def check(c, key=None):
    """inputs exist? prints '[input] <sha256>  <path>' (sha256sum format); stops at the first missing ('[missing] p', 2)"""
    keys = [key] if key else [".".join(p) for p, v in _leaves(c) if p[-1] == "inputs" and p[0] != "_meta"]
    for k in keys:
        for f in get(c, k):
            if not os.path.isfile(f):
                print(f"[missing] {f}", flush=True)
                return 2
            h = hashlib.sha256()
            with open(f, "rb") as fh:
                for b in iter(lambda: fh.read(1 << 24), b""):
                    h.update(b)
            print(f"[input] {h.hexdigest()}  {f}", flush=True)
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--preset")
    ap.add_argument("--host", help="host profile (default: env SR_HOST, else this host's name)")
    ap.add_argument("--set", action="append", default=[], metavar="SECTION.KEY=VALUE")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--get", metavar="SECTION.KEY")
    g.add_argument("--export", action="append", metavar="SECTION")
    g.add_argument("--check", nargs="?", const="", metavar="SECTION.KEY")
    g.add_argument("--dump", action="store_true")
    g.add_argument("--hash", action="store_true")
    g.add_argument("--cpuset", metavar="GPUS")
    ap.add_argument("--compact", action="store_true", help="--dump: one line")
    a = ap.parse_args(argv)
    c = load(a.preset, a.set, a.host)
    if a.get:
        v = get(c, a.get)
        print(json.dumps(v) if isinstance(v, (dict, list)) else _sh(v))
    elif a.export:
        print("\n".join([export(c, s) for s in a.export] + [f"CFG_HASH={cfg_hash(c)}"]))
    elif a.check is not None:
        return check(c, a.check or None)
    elif a.dump:
        h = cfg_hash(c)
        if a.compact:
            print(json.dumps(dict(c, _hash=h), sort_keys=True, separators=(",", ":")))
        else:
            print(json.dumps(c, indent=1))
            print(f"# hash {h}")
    elif a.hash:
        print(cfg_hash(c))
    elif a.cpuset is not None:
        print(cpuset(c, a.cpuset))
    return 0


if __name__ == "__main__":
    sys.exit(main())
