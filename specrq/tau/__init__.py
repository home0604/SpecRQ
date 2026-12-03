"""specrq.tau: teacher-forced greedy acceptance tau of self-speculative drafts that read a compressed / selected KV
(restructure step 2c, 2026-12-03; moved from experiments/26_magicvq/{tau_eval,lb_tau,mt_tau,mv_common,v12_w4}.py,
experiments/44_vq_pos/bmu_tau.py and experiments/25_kvtau/kvtau_common.py, which keep their CLIs as drivers / shims).

  model      M (layer-wise access of the HF Llama), rope / rp, EOS
  gen        target prefill + greedy generation (+ SnapKV selection, snap dict), multi-turn follow-up prefill
  views      draft names -> specs (the old spec strings), formats registry, View per kind (what the draft attends to:
             reference_kv), bits / KV-token accounting; e2e backend names resolve through specrq.attn reference_kv
  quant      fake-quant compressors (KVQuant, BlockMuQuant, ClusQuant, e11px, KIVI)
  attend     fp32 multi-part attention (and the e11px cb8q8 variant)
  wsrc       '@<src>' draft weight sources (shadow layer)
  tfpass     tf_pass: the teacher-forced target pass and the G-stream draft passes
  walk       acceptance walk, per-draft records, tau aggregation (single prompt sets, LB tasks, turns)
  multiturn  the SCBench-style multi-turn loop
Measuring a draft (driver sketch, as experiments/26_magicvq/lb_tau.py):
  specs = views.drop_full(views.draft_specs(["snapkv4096@w4", "vqph4o4b128kvL1+r128", "stream512"]), ctx)
  kvqs = views.make_kvqs(specs); vw = views.views_for(specs, kvqs); snap = gen.new_snap(views.snap_budget(specs))
  path = gen.prefill_and_generate(f, ids, gen_len, Kst, Vst, cs, snap)
  tgt, preds = tfpass.tf_pass(f, full, P, Kst, Vst, cs, vw, G, snap=snap)
  rec = {n: walk.draft_stats(pr, tgt, range(1, G + 1), N) for n, pr in preds.items()}
torch + stdlib (+ safetensors for wsrc, transformers modules passed in); never imports experiments/.
"""
