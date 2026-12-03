"""Schedule keys of the vqgen_l4 kernel (csrc/vqgen_l4.cuh): the config fields, the key string and the smem formula.
Copied verbatim from experiments/50_vq_cbspace/l4.py (FIELDS / NEWF / key / tab_bytes / ebytes / k2 / smem) in
restructure step 2b, so the runtime build of the VQ draft does not import the search driver; the search driver (l4.py)
stays in experiments and keeps its own copy. tools/check_paths_migration.py asserts that both agree.
RG (the e2e ragged-query field, added by the vqb draft) is not a search field: rg_cfg / rg_key handle it.
cfg_sizes / tpl_name / cfg_tpl (2026-12-03): the codebook template a key is built for (d, K per stage), e.g. d4K256,
d8K256x2, d8K256+K16; the vqb draft checks that a given key matches its codebook file.
"""
from __future__ import annotations

FIELDS = ("D", "LK", "S", "NW", "STG", "SUB", "RK", "RV", "MB", "LD", "LZ", "JS", "IL", "A32", "TF", "QP", "RS", "PS",
          "FC", "SC", "E0")
NEWF = ("AG", "KL", "OC", "AB", "CB8", "ACC16", "QS", "LK2")  # e11ax / e11px fields: default 0, in the key only when non-zero


def key(c):
    return "_".join(f"{f}{c[f]}" for f in FIELDS) + "".join(f"_{f}{c[f]}" for f in NEWF if c.get(f, 0))


def k2(c):
    """stage-2 K (LK2 opt-in; = K otherwise)"""
    return 1 << (c.get("LK2", 0) or c["LK"])


def tab_bytes(c):
    """table smem bytes of both sides (vqgen_l4.cuh VL::TK1 + TV1, before the 16-byte rounding)"""
    K_ = 1 << c["LK"]
    if c.get("AG", 0) == 2:  # interleaved K / V rows of 256 B, stage stride 64 KB
        return (c["S"] - 1) * 65536 + (k2(c) if c["S"] == 2 else K_) * 256
    return (K_ + (c["S"] - 1) * k2(c)) * ebytes(c) * (c["RK"] + c["RV"])


def ebytes(c):
    return (1 if c.get("CB8", 0) else 2) * c["D"]  # stored entry bytes (CB8: e4m3)


def smem(c):
    r0 = tab_bytes(c)
    if c.get("AG", 0) != 2:
        r0 = (r0 + 15) // 16 * 16
    cbt = 128 // c["D"]
    ring = 0 if c["LD"] else c["NW"] * c["STG"] * 2 * c["S"] * 16 * c["SUB"] * cbt
    rstr = 157 if c["RS"] else 128
    merge = c["NW"] * (4 * rstr + 8) * 4
    qb = 4 * 128 * 4 if (c["QP"] or c["E0"]) else 0
    reg = max(ring, merge, qb)
    base = r0 + (reg + 15) // 16 * 16 + 32
    if any(c.get(f, 0) for f in ("CB8", "ACC16", "QS")):  # e11px region (vqgen_l4.cuh VL::EXT_END)
        nh = c["D"] // 2
        nqf = 8 if c.get("CB8", 0) == 2 else (128 // c["D"] // 4) * (nh // 2) * 2
        ext = (nqf * 32 * 4 if c.get("QS", 0) else 0) + (4 * 128 * 4 if c.get("QS", 0) and c["E0"] == 1 else 0)
        base = (base + ext + 15) // 16 * 16
    return base + (16 * 1028 if c["E0"] == 2 else 0)  # E0b: worst case (splits 1, 128k)


def parse_key(k):
    """l4 key -> config dict (FIELDS in order, then the NEWF fields present)"""
    names = sorted(FIELDS + NEWF + ("RG",), key=len, reverse=True)
    c = {f: 0 for f in NEWF}
    for tok in k.split("_"):
        for f in names:
            if tok.startswith(f) and tok[len(f):].lstrip("-").isdigit():
                c[f] = int(tok[len(f):])
                break
        else:
            raise ValueError(f"key token {tok!r} of {k}")
    missing = [f for f in FIELDS if f not in c]
    assert not missing, (k, missing)
    return c


def cfg_sizes(c):
    """codebook sizes per stage of a config: [K] or [K, K2] (LK2 opt-in, else K2 = K)"""
    return [1 << c["LK"]] + ([k2(c)] if c["S"] == 2 else [])


def tpl_name(d, sizes):
    """template name of a VQ draft format: d<d>K<K1>, 2 stages d<d>K<K>x2 (same K) or d<d>K<K1>+K<K2>"""
    s = f"d{d}K{sizes[0]}"
    if len(sizes) == 2:
        s += "x2" if sizes[1] == sizes[0] else f"+K{sizes[1]}"
    return s


def cfg_tpl(c):
    return tpl_name(c["D"], cfg_sizes(c))


def rg_cfg(k, tpl=None):
    """e2e (RG) config of an l4 key: FC forced 0, RG 1; PS 0, E0 1 (128-token block mean), SC 1 required; d 4 / 8,
    K <= 256, 1 or 2 stages (vqgen_l4.cuh); tpl (template name) given: the key's D / LK / S / LK2 must match it"""
    c = parse_key(k)
    c["FC"] = 0  # the e2e combine merges the VQ slots with the bf16 window / sink slots
    c["RG"] = 1
    assert c["PS"] == 0 and c["E0"] == 1 and c["SC"] == 1 and c["D"] in (4, 8) and c["LK"] <= 8 and c["S"] in (1, 2), k
    assert tpl is None or cfg_tpl(c) == tpl, (k, cfg_tpl(c), tpl)
    return c


def rg_key(c):
    return key(c) + "_RG1"
