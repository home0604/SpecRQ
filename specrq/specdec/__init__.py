"""Attention-agnostic e2e self-speculative decoding (restructure step 2b, 2026-12-03).
  model.py       bf16 Llama-3.1-8B TP shards, decode forward, prefill
  loop.py        State, CUDA-graph capture, plan tuning dispatch, AR loop, spec rounds (draft / verify / accept /
                 on_round), static and all_active accounting, phase timing; attention only via specrq.attn
  plan_cache.py  opt-in cache of the tuned attention plans (A50)
Drivers: experiments/26_magicvq/e2e_real.py (CLI) and e2e_vqb.py (+ vqb records).
"""
