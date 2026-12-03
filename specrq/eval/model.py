"""E11 throughput model core (one implementation; used by experiments/53_template_select/{oracle_l4,speedup_ar,degeneracy}.py
and by specrq.eval fast).

    tok/s = B tau_g / (g t_step + verify(g) + t_enc) * 1000,   best g over GAMMAS
    VQ t_step      = REST + max(WIN, 0) + sum over layers of kernel us / 1000   (uniform: 32 x us / 1000)
    SnapKV t_step  = snap_step (measured e2e step), t_enc = 0
    AR tok/s       = B / ar_step * 1000

REST / WIN / verify(g) / snap_step / ar_step: results/E11/batch_grid/batch_grid.json ["<ctx>_B<B>"]["e2e_mean"]
(H200, MV_AR1=skip e2e). Kernel us per (template, ctx, B): results/E11/c1l4 tables, see kernel_table().
Times in ms, kernel costs in us. The arithmetic order of every expression is kept as in the original scripts, so their
outputs stay byte-identical (check: specrq/eval/README.md).
"""
import json
import os

REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
R = lambda *p: os.path.join(REPO, *p)  # noqa: E731
# Measured tables (tau, kernel times, batch grid, e2e raw) are read from the results root: env SPECRQ_RESULTS if set,
# else <repo>/results. Point it at your own measurements; the code never reads results through any other path.
RESULTS = os.path.abspath(os.environ.get("SPECRQ_RESULTS") or os.path.join(REPO, "results"))
RR = lambda *p: os.path.join(RESULTS, *p)  # noqa: E731
N_LAYERS = 32
BATCH_GRID = RR("E11", "batch_grid", "batch_grid.json")
C1L4 = RR("E11", "c1l4")
KERNEL_RULES = {
    "l4": "Level 4 best schedule per (template, ctx, B): c1l4/l4.json best_us",
    "l4best": "min(l4.json, l4b.json) per key (l4b = NW16 + MB128 follow-up for d4 K128 / d4 K64 / R2)",
    "AG2": "c1l4/l4ax.json table new_us only (d4 K64 / K128 / K256)",
    "latest": "min(l4.json, l4ax.json new_us, l4px.json per_wl px_us for d4 K256) (= speedup_ar.py --kernel latest)",
    "all": "min over every measured table per key: l4.json best_us, l4b.json best_us, l4ax.json new_us, l4px.json per_wl "
           "px_us (d4 K256) (fast default; 'latest' ignores l4b.json)",
}
DEFAULT_RULE = "all"  # specrq.eval fast default; the 53 scripts keep their own rules (l4 / l4best / latest)
# template id -> Level 4 kernel name (only these have a measured C1 L4 kernel cost)
L4_NAME = {"p0": "P0 d8 K256", "p6": "d4 K64", "p13": "d4 K128", "p12": "d4 K256", "r2": "R2 d8 K256 S2"}


def load_model_cfg():
    """GAMMAS, TENC from configs/defaults.toml [model] via tools/cfg.py (host -> SR_PRESET -> SR_* env), plus the module."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("specrq_cfg", R("tools", "cfg.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    c = m.load()
    return tuple(c["model"]["gammas"]), c["model"]["tenc"], c, m


# ------------------------------------------------------------------ formula
def round_ms(g, step, vf, enc):
    """one draft-verify round: g draft steps + verify(g) + per-round encode (ms)"""
    return g * step + vf[g] + enc


def tps_at(B, tau_g, g, step, vf, enc):
    return B * tau_g / round_ms(g, step, vf, enc) * 1000


def best_gamma(B, tau, step, vf, enc, gammas):
    """(tok/s, g) maximised over gammas; tau: {g: tau_g}. Ties -> larger g (tuple max, as the original scripts)."""
    return max((tps_at(B, tau[g], g, step, vf, enc), g) for g in gammas)


def tau_by_g(d, gammas, fmt="tau_g{}"):
    """{g: tau} from a tau-json draft entry {'tau_g3': ..}"""
    return {g: d[fmt.format(g)] for g in gammas}


def has_tau(d, gammas):
    return all(f"tau_g{g}" in d for g in gammas)


# ------------------------------------------------------------------ step constants (batch grid)
def load_grid(path=BATCH_GRID):
    return json.load(open(path))


def grid_cell(G, ctx, B):
    """batch-grid e2e_mean entry of (ctx, B), or None if not measured"""
    return G.get(f"{ctx}_B{B}", {}).get("e2e_mean")


def verify_ms(e, gammas):
    return {g: e["verify"][str(g)] for g in gammas}


def base_step(e):
    """non-attention part of a draft step: REST + max(WIN, 0) (ms)"""
    return e["rest"] + max(e["win"], 0.0)


def vq_step(e, us, layers=N_LAYERS):
    """uniform VQ draft step: REST + WIN + layers x kernel us / 1000"""
    return base_step(e) + layers * us / 1000


def vq_step_layers(e, us_list):
    """per-layer VQ draft step: REST + WIN + sum_l us_l / 1000. Equal costs are grouped (n x us), so a uniform list gives
    exactly vq_step(e, us)."""
    cnt = {}
    for u in us_list:
        cnt[u] = cnt.get(u, 0) + 1
    return base_step(e) + sum(n * u for u, n in cnt.items()) / 1000


def snap_step(G, ctx, B, fi_us=None):
    """SnapKV draft step (ms). fi_us: fastest measured SnapKV-4096 attention (us) -> replace the e2e attention [I]"""
    e = G[f"{ctx}_B{B}"]["e2e_mean"]
    s = e["snap_step"]
    if fi_us is not None:
        s -= N_LAYERS * (G[f"{ctx}_B{B}"]["snapkv_attn_us"] - fi_us) / 1000
    return s


def snap_fi_table():
    """{(ctx, B): fastest non-ours SnapKV-4096 attention us} from results/E11/snapsched/h200_raw.json"""
    S = json.load(open(RR("E11", "snapsched", "h200_raw.json")))
    fi = {}
    for c in S.get("cases") or S.get("rows"):
        if c.get("kind") == "snapkv" and c["impl"] != "ours":
            k = (c["n"], c["B"])
            fi[k] = min(fi.get(k, 1e9), c["t_us"])
    return fi


def ar_tps(e, B):
    return B / e["ar_step"] * 1000


# ------------------------------------------------------------------ kernel costs (H200, us per layer call)
def kernel_table(rule="l4"):
    """{'<L4 name>|<ctx>|<B>': us} under one of KERNEL_RULES"""
    if rule not in KERNEL_RULES:
        raise ValueError(f"kernel rule {rule!r} not in {list(KERNEL_RULES)}")
    L4 = json.load(open(os.path.join(C1L4, "l4.json")))
    T = {k: v["best_us"] for k, v in L4.items() if isinstance(v, dict) and "best_us" in v}
    if rule == "l4best":
        L4b = json.load(open(os.path.join(C1L4, "l4b.json")))
        T = {k: (min(u, L4b[k]["best_us"]) if k in L4b else u) for k, u in T.items()}
    elif rule == "AG2":
        T = {f"{r['name']}|{r['n']}|{r['B']}": r["new_us"]
             for r in json.load(open(os.path.join(C1L4, "l4ax.json")))["table"]}
    elif rule == "latest":
        for t in json.load(open(os.path.join(C1L4, "l4ax.json")))["table"]:
            k = f"{t['name']}|{t['n']}|{t['B']}"
            T[k] = min(T[k], t["new_us"])
        for t in json.load(open(os.path.join(C1L4, "l4px.json")))["per_wl"]:
            k = f"d4 K256|{t['n']}|{t['B']}"
            T[k] = min(T[k], t["px_us"])
    elif rule == "all":
        cand = [(k, v["best_us"]) for k, v in json.load(open(os.path.join(C1L4, "l4b.json"))).items()
                if isinstance(v, dict) and "best_us" in v]
        cand += [(f"{t['name']}|{t['n']}|{t['B']}", t["new_us"])
                 for t in json.load(open(os.path.join(C1L4, "l4ax.json")))["table"]]
        cand += [(f"d4 K256|{t['n']}|{t['B']}", t["px_us"]) for t in json.load(open(os.path.join(C1L4, "l4px.json")))["per_wl"]]
        for k, u in cand:
            T[k] = min(T[k], u) if k in T else u
    return T


def kernel_us(T, name, ctx, B):
    """us of L4 kernel `name` at (ctx, B), None if not measured"""
    return T.get(f"{name}|{ctx}|{B}")


def kernel_src(rule):
    return {"l4": "results/E11/c1l4/l4.json best_us", "l4best": "results/E11/c1l4/{l4,l4b}.json best_us (min)",
            "AG2": "results/E11/c1l4/l4ax.json table new_us",
            "latest": "results/E11/c1l4/{l4.json best_us, l4ax.json new_us, l4px.json px_us} (min)",
            "all": "results/E11/c1l4/{l4.json best_us, l4b.json best_us, l4ax.json new_us, l4px.json px_us} (min)"}[rule]
