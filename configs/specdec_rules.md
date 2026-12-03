# Speculative-decoding evaluation rules (SpecRQ E7 / E11)

How speculative-decoding numbers in this repo are produced, counted and compared. These are the current rules, not search axes.
User request, 2026-12-01: "이건 spec dec rule로 별도 정리하자".

- The search space and evaluation stages live in `configs/search_space.toml`, rendered to `configs/search_space.md`.
- Run defaults live in `configs/defaults.toml` and the presets.
- Change a rule here on purpose, with a date and a reason.
- Results must say when they deviate from a rule.

## 1. Setting

- **Exact (lossless) speculative decoding, greedy.** The draft proposes γ tokens and the target verifies them in one forward. Output equals the target's greedy output up to bf16 near-ties (A51). Draft error appears only as speed, through τ, so throughput is the single metric.
- **Target:** Llama-3.1-8B-Instruct (rev 0e9e39f), bf16 weights and bf16 KV.
- **Draft:** the same model with Marlin INT4 g128 weights (`@w4`) and a compressed KV:
  - VQ d4 K256 h4o4 + 128-token block mean, exact sinks 16, bf16 recent window 128;
  - or SnapKV-4096.
- **MHA models:** only in the QuantSpec reproduction (Llama-2-7B-32K-Instruct); our method stays on Llama-3.1.

## 2. Definitions

| term | definition |
|---|---|
| τ_γ | mean tokens committed per round (accepted draft tokens + 1 bonus), at draft length γ |
| acceptance rate (QuantSpec metric) | (τ_γ − 1) / γ, or the per-prompt mean of accepted / (γ × rounds) (`summarize_tau_cells.py --accept_rate`) |
| round time | γ × t_step(draft) + t_verify(γ + 1 tokens) + t_enc (VQ code append; 0 for SnapKV) + accept / host |
| tok/s | B × τ_γ / round time (modeled), or tokens / decode wall time (measured) |
| × AR | tok/s / tok/s of autoregressive target decode in the same process (measured) or the same batch-grid cell (modeled) |
| incl. prefill + encode | B × gen / (prefill + compression or encode + B × gen / decode tok/s) |
| break-even length | generation length at which incl.-prefill tok/s equals that of AR (or of SnapKV) |

## 3. τ measurement (teacher-forced, stage 2)

- Tools: `lb_tau.py` / `bmu_tau.py` (experiments/44_vq_pos). The target's greedy continuation is generated once. Each draft is scored on it round by round.
- Protocol: n 4 prompts per cell, G 10 (γ up to 10, reported at γ 3 / 4 / 6 / 10), gen 256, min_gen 32.
- Stop:
  - e44bench and SCBench prompts use the Llama-3.1 chat template and stop at EOS {128001, 128008, 128009}, EOS included.
  - The old RULER cells have no stop sequence and measure free continuation (A33). They are kept only with that caveat.
- Short-answer cells (inf_kv / inf_enqa / inf_codedebug) use all 9 prompts with min_gen 1 (e44bench).
- Anchors: SnapKV-4096 and the old k-means p12 draft must reproduce their earlier τ exactly in every new τ job.

## 4. End-to-end measurement (stage 5)

- Harness: `experiments/26_magicvq/run_e2e_govreport_h200.sh` with a preset (`configs/presets/e11gov2.toml`, `e11pg.toml`), or `python -m specrq.eval real plan`.
- Rules for every run:
  - H200, TP 1, one fresh process per shape;
  - empty GPU (< 2 GB used, no co-tenant);
  - CPU pinning from the host profile;
  - verify-attention plan cache on (A50);
  - CUDA VQ encoder;
  - timed reps after a warm-up rep;
  - median over reps.
- **Generation length:** fixed per shape (B:gen).

  | task | shapes | why |
  |---|---|---|
  | LB-Cite gov_report 32k (e11gov2) | B1 / B4 ×3 / B8 at gen 256, then B1 / B4 / B8 at gen 512 | long-output task |
  | PG-19 32k, P 32672 (e11pg) | B8 rows 40–47 and B16 rows 80–95 at gen 80 and 256; B24 rows 80–103 at gen 256 (γ3) | gen 80 and the rows are the official MagicDec benchmark setting (results/E7/magicdec_h200); 256 added for our comparison |

- **EOS is not a stop in e2e decode.** `e2e_real.py` defines the EOS ids, but the decode loop does not check them, so a row keeps generating after its answer ends (free continuation).
- **Accounting:** `all_active`, the MagicDec official accounting.
  - Every row is active in every round. The batch stops when the first row reaches gen new tokens. tok/s counts every token of every row; rows overshoot by at most γ.
  - The `static` mode, where finished rows sit idle, exists (`--accounting both`). It is not used in the reported numbers.
- **Reported per shape:** decode-only tok/s and × AR, incl. prefill + encode tok/s and × AR, break-even length vs AR and vs SnapKV, τ, and the per-round step split.
- **Encode cost is always reported** (CLAUDE.md rule). No gain is claimed without it.

## 5. Modeled throughput (stage 4, `python -m specrq.eval fast`)

- Model: tok/s = B τ_γ / (γ t_step + verify(γ) + t_enc), best γ in {3, 4, 6, 10}. VQ t_step = REST + WIN + 32 × kernel µs. AR and SnapKV steps come from results/E11/batch_grid.
- Assumptions, stated in every fast report:
  - A1: τ is independent of B, and teacher-forced τ = generation τ;
  - A2: the step is additive;
  - A3: the verify / encode models.
- Fidelity tier on every row: `predicted` / `composed` / `measured`.
- Known gaps (A55):
  - SnapKV B1 e2e τ is 10–17 % below teacher-forced τ;
  - VQ step at B8 is +6–7 % over the model;
  - fast uses EOS-stopped teacher-forced τ, while e2e decodes past EOS at a fixed length.

## 6. Baselines

### AR baseline (decision 2026-12-01)
- **Main:** AR in our own harness, with every component optimized the same way as the spec runs.
  - Same target: bf16 weights and KV.
  - Attention per shape = the faster of our kernel and FlashInfer (`--bf16_attn fi`).
  - Fused elementwise / norm (`--fuse`), one CUDA graph per step.
  - The verify path gets the same treatment.
- **External check:** official MagicDec AR on the same rows.
  - PG-19 32k B8: ours 13.5 ms vs official 13.8 ms per step (A58, e11fi).
  - A result may not use an AR that is slower than this check.
- **Not now:** serving systems (vLLM / SGLang). The claim is methodological (static batch, single GPU), so state that scope. Revisit if the paper targets a serving or systems claim.
- **Context only:** the bandwidth bound of AR (weight + KV bytes / HBM bandwidth), reported as headroom, never as the denominator.


### MagicDec (official, results/E7/magicdec_h200)
- Code: @09cd671, unmodified; env magicdec25.
- Setting: `--compile --benchmark`, prefill 32672, max_len 32768, PG-19 from its repo.
- Drafts: SnapKV-4097 and StreamingLLM-513, γ3, B8 / B16. Their run stops at gen 80.
- Our matching rows: e11pg gen 80, same rows. Our draft weights are INT4; MagicDec's draft is bf16.

### QuantSpec (official reproduction + ablation, results/E7/quantspec_h200)
- Code: SqueezeAILab/QuantSpec @6613667.
- Two changes only, both recorded as diffs:
  - the B>1 shape fix, `[:, -1:]`;
  - Marlin tile (64,256), the A10 workaround on sm_90.
- Its target reads an INT8 (upper + lower 4-bit) KV, not bf16. State this next to every comparison.
- No decode-time re-quantization: the 257-token residual buffer caps generation (A53).
  - pg19 32672: gen 80, matching MagicDec and below its cap of about 89 at γ6.
  - Multi-LexSum 32448: gen 48.
  - 8k prefix crashes.
- B>1 output is unreliable: rows use row 0's cache lengths. B>1 rows are labelled, and the decomposition is B1 only.
- Its printed tok/s for B>1 is off by B² as a ratio. We recompute it from its own totals.
- Stop rule: Llama-2 ids (bonus id 2 or 0), correct only on Llama-2 models (A42).
- Spec runs use fp16; its AR baseline uses bf16.
- `--wq` quantizes the draft MLP only, with our Marlin GPTQ checkpoints (pile_val 128 × 2048, g128).
  - Llama-3.1: int4_marlin_gptq_g128_pile128x2048.
  - Llama-2-32K: same recipe.
- Decomposition, all inside its code:
  - AR_int8 / AR_bf16: INT8 target;
  - QS(no wq) / AR_int8: spec with the KV-quantized draft;
  - QS(wq) / QS(no wq): draft weights;
  - plus the GQA repeat_kv copy cost (Llama-3.1) vs none (Llama-2 MHA).

### SnapKV-4096 (ours)
- 4096 selected tokens in bf16, INT4 draft weights, the same harness and accounting as VQ.
- It is the anchor in every τ job.

## 7. Not part of the rules now (user 2026-12-01)

- Natural-length runs that stop at EOS.
- tok/s vs generation-length curves.
- Position-resolved τ.
- These may be added later as an explicit protocol change.
