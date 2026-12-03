"""VQ attention kernel build / accuracy check / timing over a kernel search space, = experiments/50_vq_cbspace/l4.py
(the equal-budget search protocol is experiments/50_vq_cbspace/full_v1.py: `python benchmarks/kernel_search.py full_v1 ..`).
Needs an otherwise idle GPU. A chosen kernel key is passed to the e2e run with --vqb_key KEY (or TEMPLATE=KEY).
"""
import sys

from _forward import forward

if __name__ == "__main__":
    a = sys.argv[1:]
    if a[:1] == ["full_v1"]:
        forward("experiments/50_vq_cbspace/full_v1.py", a[1:], "equal-budget kernel search protocol full_v1")
    forward("experiments/50_vq_cbspace/l4.py", a, "VQ attention kernel build, accuracy check and timing (Level 4)")
