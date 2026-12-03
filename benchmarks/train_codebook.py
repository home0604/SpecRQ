"""Codebook training steps, each = an existing driver (argv after the step name forwarded unchanged):

  collect    experiments/26_magicvq/rqd_collect.py       K / V activation dump for k-means (41 GB)
  kmeans     experiments/50_vq_cbspace/cb_quality.py      k-means codebooks + attention-output quality (--save_cb)
  export     experiments/50_vq_cbspace/export_cb.py       k-means codebooks -> codebook file (cb_<tag>.pt)
  finetune   experiments/26_magicvq/rqd_e2e.py            e2e (total-variation) fine-tune of a codebook
  export_ft  experiments/55_cb_objective/export_h4.py     fine-tuned codebook -> codebook file
  mix        experiments/50_vq_cbspace/mix_cb.py          per-layer mix of two codebook files
Usage: python benchmarks/train_codebook.py <step> [driver args ..]   (arguments of cb_h4o4: bundle cb_train_h4o4.json)
"""
import sys

from _forward import subcommands

STEPS = {
    "collect": ("experiments/26_magicvq/rqd_collect.py", (), "K / V activation dump for k-means"),
    "kmeans": ("experiments/50_vq_cbspace/cb_quality.py", (), "k-means codebooks + attention-output quality"),
    "export": ("experiments/50_vq_cbspace/export_cb.py", (), "k-means codebooks -> codebook file"),
    "finetune": ("experiments/26_magicvq/rqd_e2e.py", (), "e2e (total-variation) fine-tune"),
    "export_ft": ("experiments/55_cb_objective/export_h4.py", (), "fine-tuned codebook -> codebook file"),
    "mix": ("experiments/50_vq_cbspace/mix_cb.py", (), "per-layer mix of two codebook files"),
}

if __name__ == "__main__":
    subcommands("benchmarks/train_codebook.py", STEPS, sys.argv[1:], "codebook training (k-means, e2e fine-tune, export)")
