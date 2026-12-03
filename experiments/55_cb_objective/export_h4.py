"""E11 H4: export a trained codebook (rqd_train --merge / rqd_e2e output, --bmu 128, started from cb_km_p12) into the kvtau
'p' format exactly as cb_km_p12.pt (50_vq_cbspace/export_cb.py): same keys, cb[l][kv][0] fp16 [Hkv, 256, 4], mu = 0 fp16,
sd = the trained sd (fp16); 'trained' records the source. Output: <CB>/cb_<tag>.pt (bmu_tau fallback path; tag lowercase).
Checks: structure equal to the init file, mu exactly 0, finite, and loads through KVQuant + BlockMuQuant(128, 'KV').
Restructure step 2d (2026-12-03): the export and the load check are specrq.train.export (export_trained, load_check);
CB = configs/defaults.toml paths.cb_dir (was the same literal; SR_PATHS_CB_DIR moves CB and KM together).
Usage: python experiments/55_cb_objective/export_h4.py --src <cb_train_h4o2.pt> --tag h4o2 [--note ...]
"""
import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.abspath(os.path.join(HERE, "..", "..")))  # repo root
from specrq import paths as SP  # noqa: E402  (configs/defaults.toml [paths])
from specrq.train import export as TX  # noqa: E402

CB = SP.get("cb_dir")
KM = f"{CB}/cb_km_p12.pt"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--note", default="")
    a = ap.parse_args()
    out, tr, _ = TX.export_trained(a.src, KM, a.tag, CB, "e11h4:", kind_default="layer-local", note=a.note,
                                   single_stage=True)
    # load check through the eval path (as experiments/52_e44km/check_cb.py, with the cb_<tag>.pt name)
    q, msg, h = TX.load_check(out, 1)
    print(out, "d", q.d, "sizes", q.sizes, "|", " | ".join(msg), "| sha256", h, flush=True)


if __name__ == "__main__":
    main()
