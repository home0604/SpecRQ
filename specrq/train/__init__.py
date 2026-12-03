"""specrq.train: training of the KV codebooks the current results use (restructure step 2d, 2026-12-03).

  data      the rqd_collect K / V / Q dumps (paths.acts): RoPE tables, post-RoPE rotation at random offsets, block-mean
            removal (specrq.vq.norm), k-means sample rows, sd normalisation, e2e query positions
  kmeans    k-means codebook configs (P0 ... P16, R2, R3, Q*, head-group / sh, position groups pg / pgK) and training
  quality   proxy metrics (attention-output error after o_proj, K / V MSE) and the cb_quality per-offset loop
  finetune  trainable STE quantizer Q and the layer-local gradient fine-tune (rqd_train)
  e2e       end-to-end output-distribution fine-tune (rqd_e2e train / eval)
  export    'p'-format files: k-means exports (cb_km_*), trained exports (cb_h4o*, cb_pc_*_o4), the load checks
Objectives (unchanged; one line each):
  kmeans            Lloyd k-means (12 it.) of the MSE of z = (x - m_block128) / sd, greedy residual over stages
  finetune attn     sum ||(o_hat - o) W_o^T||^2 / sum ||o W_o^T||^2 over sampled queries (sinks 16 + window R exact)
  finetune mse      ||K_hat - K||^2 / ||K||^2 + ||V_hat - V||^2 / ||V||^2 over the VQ-read positions
  finetune nest     W * attn(stage 1) + attn(stages 1+2) (+ normalised / Lagrangian variants)
  e2e kl / tv / ce  KL(p_t || p_d) / 0.5 |p_t - p_d|_1 / CE(target top-1) + beta relu(delta - margin) (klce = kl + ...)
Producer path of the current codebooks:
  rqd_collect (dumps) -> cb_quality --save_cb (kmeans.train_layer) -> export_cb (export.export_km) -> cb_km_p12 / p0 /
  p16 / ...; cb_km_p12 -> rqd_e2e train --bmu 128 --loss tv (e2e.train) -> export_h4 (export.export_trained) -> cb_h4o4;
  mixes: experiments/50_vq_cbspace/mix_cb.py over specrq.vq.mix.
Example (one config, layers 0..31, as cb_quality --device cuda --no_anchors --save_cb):
  from specrq.train import data as TD, export as TX, kmeans as TK
  meta = json.load(open(f"{TD.ACTS}/meta.json"))   # then per layer l:
  sd, cbs = TK.train_layer(l, meta, {10, 14, 18}, ["P12"], 4096, 262144, torch.Generator().manual_seed(1000 + l), "cuda")
  torch.save({"sd": sd, "cbs": cbs, "configs": {"P12": list(TK.CONFIGS["P12"])}, "args": {...}}, f"{d}/L{l}.pt")
  then TX.export_km(d, out_dir, ["P12"]) -> out_dir/cb_km_p12.pt (needs L0..L31).
torch + stdlib (+ safetensors / transformers inside functions); never imports experiments/.
"""
