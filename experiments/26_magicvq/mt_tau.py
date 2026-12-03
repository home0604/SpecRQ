"""E11 multi-turn (shared-context) greedy tau: lb_tau.py --multiturn <prompt file> (opt-in; lb_tau's default path is
unchanged). Prompt files: experiments/63_scbench/make_scbench_prompts.py (SCBench multi-turn, golden context).

Restructure step 2c (2026-12-03): the turn loop, its semantics (turn 1 prefill, follow-ups on the cached prompt KV,
what each draft keeps across turns) and the aggregation moved to specrq/tau/multiturn.py (docstring there); the
follow-up prefill is specrq.tau.gen.extend_and_generate. This module keeps the old names for lb_tau.py / test_mt.py:
run(a, f, tok, specs, kvqs, Kst, Vst, cs, out_dir, t0[, snap]) with the SCBench scorer (experiments/63_scbench/
scb_score.py), extend_and_generate, ref_in_pred, agg_turns.
Output: <OUTROOT>/lb/tau_<run>_mt_<file stem>.json; agg per turn index, over turns >= 2 (the key number) and all.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "63_scbench"))
import tau_eval as TE  # noqa: E402
from mv_common import EOS, MODEL, OUTROOT, attend  # noqa: E402,F401
import scb_score  # noqa: E402
from specrq.tau import multiturn as TM  # noqa: E402
from specrq.tau.gen import extend_and_generate  # noqa: E402,F401
from specrq.tau.multiturn import ref_in_pred  # noqa: E402,F401
from specrq.tau.walk import agg_turns  # noqa: E402,F401


def run(a, f, tok, specs, kvqs, Kst, Vst, cs, out_dir, t0, snap=None):
    """snap: the SnapKV selection state of the caller (lb_tau.py); None = tau_eval.SNAP (the old module global)"""
    return TM.run(a, f, tok, specs, kvqs, Kst, Vst, cs, out_dir, t0, snap=TE.SNAP if snap is None else snap,
                  scorer=scb_score, model=MODEL, prompt_root=os.path.join(OUTROOT, "e2e_real", "scbench"))
