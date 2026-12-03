"""E7 magicvq: shared pieces for the tau evaluation of compressed-KV self-speculative drafts (MagicDec-style).

Target = Llama-3.1-8B-Instruct, bf16 weights, bf16 full KV. Draft = the same weights, reading a compressed KV:
  evict<B>   : StreamingLLM / MagicDec eviction, 16 attention sinks + the most recent B - 16 tokens (MagicDec's
               KVCache.prefill_draft keeps cache[:, :16] + the last kv_len - 16 tokens). True absolute RoPE positions
               are used (MagicDec re-indexes positions inside its draft buffer; differs only in the sink-query distance).
  vq<fmt>L<k>: every token of the context VQ-encoded (pre-RoPE K, plain V, per-(layer, K/V, kv-head) codebooks,
               channel-standardized, Meta RoPE-pair layout; codebooks fitted on pile-val KV), first k stages read;
               positions 0..15 (attention sinks, same 16 as the eviction draft) kept bf16.
  vq..+r<R>  : hybrid, bf16 for the R most recent positions (relative to the query) and VQ before.
  kivi<b>    : KIVI-like scalar baseline, K per-channel asymmetric over groups of 128 tokens, V per-token asymmetric
               over the 128 channels of a head (b-bit codes + fp16 scale/zero: b + 0.25 bit/elem); in-round tokens bf16.
Round semantics (exact for greedy acceptance, teacher-forced along the target's greedy path): draft step m (1..G) of a
round that starts at position p queries position i = p + m - 1 and reads (a) the context, positions j <= i - m = p - 1:
the TARGET's KV (computed by the target; for compressed drafts in the draft's compressed form, i.e. accepted tokens
are re-encoded from the verified target KV), restricted by the eviction window for evict drafts, and (b) its own KV
for positions p .. i, computed by draft steps 1..m (stored in the draft's format: VQ drafts encode their own new
tokens, eviction / KIVI / hybrid keep them bf16). Attention for target and drafts: fp32 scores/softmax/PV.
Restructure step 2c (2026-12-03): the draft grammar, formats (CB / POST / make_quant), bits, kivi_fake and attend moved to
specrq/tau (views.py, quant.py, attend.py) and are re-exported here unchanged; this module keeps the paths, the PG-19
prompt builders and the CommVQ / GSRQ quantizer factories (registered into specrq.tau.views.FACTORIES on import).
"""
from __future__ import annotations

import glob
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(HERE, "..", "25_kvtau"))
from kvtau_common import KVQuant, rope  # noqa: E402,F401  (read-only reuse; = specrq.tau.quant.KVQuant / model.rope)
if REPO not in sys.path:
    sys.path.append(REPO)
from specrq import paths as SP  # noqa: E402  (configs/defaults.toml [paths])
from specrq.tau import views as _TV  # noqa: E402  (draft grammar, formats, bits: restructure step 2c)
# moved to specrq/tau (restructure step 2c, 2026-12-03), re-exported unchanged; CB / POST are the registry's own dict / set
from specrq.tau.attend import attend  # noqa: E402,F401
from specrq.tau.model import EOS  # noqa: E402,F401
from specrq.tau.quant import BF16_TOKEN_BYTES, kivi_fake  # noqa: E402,F401
from specrq.tau.views import CB, POST, SINKS, bits_of, cb_bytes, draft_specs, kv_tokens_equiv, make_quant  # noqa: E402,F401

MODEL = SP.get("model")
PG19 = SP.get("pg19")
OUTROOT = SP.get("outroot")


def _cv_quant(fmt):  # CommVQ: cv1 / cv2 (official gumbel encode), cv1a / cv2a (argmax encode); suffix n: no sinks
    from commvq_quant import CVQuant
    return CVQuant(int(fmt[2]), "argmax" if "a" in fmt[3:] else "gumbel")


def _gs_quant(fmt):
    from gsrq import GSQuant
    return GSQuant(CB[fmt])


if not any(p == "cv" for p, _ in _TV.FACTORIES):  # the experiment-side quantizers of specrq.tau.views.make_quant
    _TV.FACTORIES += [("cv", _cv_quant), ("g", _gs_quant)]

QUESTIONS = [
    "Summarize what happens in this passage in five sentences.",
    "Who are the main characters in this text, and how would you describe each of them?",
    "Describe the setting of this passage and the mood it creates.",
    "What is the central conflict in this passage? Explain briefly.",
    "List the most important events in this passage in order.",
    "Write a short review of this passage as if for a literary magazine.",
    "Explain what the narrator thinks about the other characters.",
    "What questions does this passage leave unanswered? List them.",
]


# ---------------------------------------------------------------- prompts
def load_books(tok, n, min_tokens, max_chars=600000):
    import pandas as pd
    df = pd.concat(pd.read_parquet(f) for f in sorted(glob.glob(f"{PG19}/*.parquet")))
    books = []
    for text in df["text"]:
        ids = tok(text[:max_chars], add_special_tokens=False).input_ids
        if len(ids) >= min_tokens:
            books.append(ids)
        if len(books) >= n:
            break
    return books


def build_prompts(tok, books, ctx, n, sets=("pg19", "chat")):
    """pg19: BOS + first ctx-1 tokens of book i (raw continuation, MagicDec-style); chat: Llama-3.1 chat template with
    an excerpt from token 8192 of book n+i plus a question (instruction-style long context; built locally, no
    standard long-context instruction benchmark is cached)."""
    bos = [tok.bos_token_id]
    out = {}
    if "pg19" in sets:
        out["pg19"] = [torch.tensor(bos + b[: ctx - 1]) for b in books[:n]]
    if "chat" in sets:
        out["chat"] = []
        for i, b in enumerate(books[n: 2 * n]):
            q = QUESTIONS[i % len(QUESTIONS)]
            lo, hi, best = 50, ctx, None
            while lo <= hi:
                mid = (lo + hi) // 2
                doc = tok.decode(b[8192: 8192 + mid])
                msg = [{"role": "user", "content": f"Read the following text.\n\n<text>\n{doc}\n</text>\n\n{q}"}]
                ids = tok.apply_chat_template(msg, tokenize=True, add_generation_prompt=True)
                if len(ids) <= ctx:
                    best, lo = ids, mid + 1
                else:
                    hi = mid - 1
            out["chat"].append(torch.tensor(best))
    return out
