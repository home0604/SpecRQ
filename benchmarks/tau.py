"""Teacher-forced tau (tokens per round) of draft attentions, = experiments/44_vq_pos/bmu_tau.py lb_tau.py.

  python benchmarks/tau.py --ctx 8192 --tasks e2e:pg19 --n 1 --G 10 --gen 64 --min_gen 32 --run quick \
      --drafts snapkv4096 vqph4o4b128kvL1+r128
Multi-turn: add --multiturn <SCBench prompt file or name>. Draft names: tau names (specrq/tau/views.py) or e2e backend
names (resolved through the backend's reference_kv); plug-ins: env SR_ATTN_MODULES or --attn_module FILE.
"""
import sys

from _forward import forward

if __name__ == "__main__":
    forward("experiments/44_vq_pos/bmu_tau.py", sys.argv[1:],
            "teacher-forced tau of drafts (record: paths.tau_lb/tau_<run>_<task>_ctx<ctx>.json)", pre=("lb_tau.py",))
