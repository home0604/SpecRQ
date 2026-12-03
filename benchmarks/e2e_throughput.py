"""End-to-end throughput (AR vs spec-dec with a draft attention backend), = experiments/26_magicvq/e2e_vqb.py.

Run under torchrun (one process per GPU):
  python -m torch.distributed.run --standalone --nproc_per_node 1 benchmarks/e2e_throughput.py --task pg19 --ctx 8192 \
      --B 1 --gen 64 --reps 3 --tag quick --accounting all_active --configs ar stream512:3 vqph4o4b128kvL1+r128:3
Config names: specrq.attn (README "Available attention backends"); plug-ins: env SR_ATTN_MODULES or --attn_module FILE.
"""
import sys

from _forward import forward

if __name__ == "__main__":
    forward("experiments/26_magicvq/e2e_vqb.py", sys.argv[1:],
            "e2e throughput: AR and spec-dec configs '<draft>:<gamma>' in one process (record: paths.e2e_real/run_<tag>_..json)")
