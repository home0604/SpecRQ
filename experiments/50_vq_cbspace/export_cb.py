"""Assemble the per-layer k-means codebooks of cb_quality.py --save_cb into kvtau 'p'-format files (one per config),
for tau runs with bmu_tau.py block-mean formats (E44_BMU="<tag>:128:KV").

File layout = cb_d8K256x2_post_cn_*.pt: d, sizes, layout 'hf', post_rope True, cb[l][kv][stage] fp16 [Hkv, K_s, d],
mu[l][kv] = 0 [Hkv, 128], sd[l][kv] = the sd of (x - block mean) on the training tokens. With BlockMuQuant (block 128,
K and V) the codebook then sees (x - m_b) / sd, exactly as cb_quality trained and evaluated it.
Output: <outdir>/cb_km_<cfg lowercase>.pt (bmu_tau tag 'km_<cfg lowercase>', e.g. km_p12).
Position-group configs (cb_quality '<base>pg<g>' / '<base>pgK<g>', per-layer file key 'pos_groups'): each [H, g, K, d]
group codebook is expanded to its D / d positions (duplicated) and written with per_pos True, cb [H * D / d, K, d]
(index h * D / d + p, the KVQuant per_pos order); both sides are expanded (a side with g = 1 repeats its per-head table).
Usage (paths.* = configs/defaults.toml [paths], e.g. python3 tools/cfg.py --get paths.cbq):
       python experiments/50_vq_cbspace/export_cb.py --src <paths.cbq>/km --out <paths.cb_dir>
       python experiments/50_vq_cbspace/export_cb.py --check <paths.cbq>/km_pg/L2.pt --configs P12pg8
         (CPU: encode / decode one layer through bmu_tau's BlockMuQuant + KVQuant per_pos path == cb_quality's recon)
Restructure step 2d (2026-12-03): config_st, check and the export itself moved to specrq/train/export.py (export_km);
this file keeps the CLI and output names.
"""
import argparse
import os
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")))  # repo root
from specrq.vq.codec import pg_expand  # noqa: E402,F401  (moved from this file, restructure step 2a)
from specrq.vq.format import p_dict  # noqa: E402,F401
from specrq.train import export as TX  # noqa: E402
from specrq.train.export import check, config_st  # noqa: E402,F401  (moved here, step 2d)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src")
    ap.add_argument("--out")
    ap.add_argument("--configs", default=None, help="comma list (default: all in the per-layer files)")
    ap.add_argument("--tag_suffix", default="", help="appended to the tag, e.g. n64 for a block-size sweep (default none)")
    ap.add_argument("--combos", default=None, help="comma list of K/V combos 'KCFG/VCFG' (same d, e.g. P15/P13): one file per "
                    "combo, K side from KCFG, V side from VCFG, tag km_k<kcfg>v<vcfg><suffix> (12-01 codebook-axes study)")
    ap.add_argument("--check", default=None, help="one per-layer file: CPU equality check of the tau path (see Usage)")
    a = ap.parse_args()
    if a.check:
        return check(a.check, a.configs.split(",") if a.configs else None)
    assert a.src and a.out, "--src and --out are required (except with --check)"
    TX.export_km(a.src, a.out, a.configs.split(",") if a.configs else None, a.tag_suffix,
                 a.combos.split(",") if a.combos else None)


if __name__ == "__main__":
    main()
