"""Load configs/search_space.toml and validate statuses (python >= 3.11, tomllib); dropped(): toml values missing in the md."""
import os
import tomllib

REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
SRC = os.path.join(REPO, "configs", "search_space.toml")
DST = os.path.join(REPO, "configs", "search_space.md")
ORDER = ["running", "screened", "open", "searched", "fixed", "parked", "rejected"]
TIERS = ["predicted", "composed", "measured"]
COVERED = ("meta", "fixed", "workload", "composition", "layer", "parked", "rejected", "evaluation", "search_protocol")


def validate(t):
    """Assert every axis / mode / parked entry has a known status, composition.default names a mode table (a dict entry
    with a status), and the optional [evaluation] section is well formed (stages ordered 0..n-1, each with tool / cost /
    gate; tiers = TIERS)."""
    groups = {"composition": t["composition"], "layer.codebook": t["layer"]["codebook"],
              "layer.kernel": t["layer"]["kernel"], "parked": t.get("parked", {})}
    for g, d in groups.items():
        for n, v in d.items():
            if isinstance(v, dict) or g == "parked":
                assert isinstance(v, dict) and v.get("status") in ORDER, \
                    f"{g}.{n}: bad status {v.get('status') if isinstance(v, dict) else v!r}"
    dflt = t["composition"]["default"]
    assert isinstance(t["composition"].get(dflt), dict) and "status" in t["composition"][dflt], \
        f"composition.default {dflt!r} must name a mode table [composition.{dflt}] with a status"
    ev = t.get("evaluation")
    if ev is not None:
        st = [v for v in ev["stages"].values()]
        assert [s["order"] for s in st] == list(range(len(st))), "evaluation.stages: order must be 0..n-1 in file order"
        for n, s in ev["stages"].items():
            for k in ("name", "tool", "cost", "gate"):
                assert s.get(k), f"evaluation.stages.{n}: missing {k}"
        assert list(ev["tiers"]) == TIERS, f"evaluation.tiers must be {TIERS}"
        assert set(ev["assumptions"]) >= {"A1", "A2", "A3"}, "evaluation.assumptions must define A1-A3"
    return t


def load(path=SRC):
    with open(path, "rb") as f:
        t = tomllib.load(f)
    return validate(t)


def _leaves(d, path):
    """(dotted path, value) for every scalar / list item under d; entry names of tables are yielded as values too"""
    for k, v in d.items():
        p = f"{path}.{k}"
        if isinstance(v, dict):
            yield p + " (name)", k
            yield from _leaves(v, p)
        elif isinstance(v, list):
            for i, x in enumerate(v):
                if isinstance(x, dict):
                    yield from _leaves(x, f"{p}[{i}]")
                else:
                    yield f"{p}[{i}]", x
        else:
            yield p, v


def dropped(t, md, sections=COVERED):
    """dotted toml paths whose value does not occur in the rendered md (raw or with '|' escaped), plus top-level
    sections the renderer does not know. Empty list = nothing silently dropped."""
    out = [f"{s} (section not rendered)" for s in t if s not in sections]
    for s in sections:
        if s not in t:
            continue
        for p, v in _leaves(t[s], s):
            sv = str(v)
            if sv not in md and sv.replace("|", "\\|") not in md:
                out.append(p)
    return out
