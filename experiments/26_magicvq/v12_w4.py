"""E7 magicvq v12: tau of self-spec drafts whose WEIGHTS come from another source (QuantSpec-style INT4) in addition to
the compressed KV. Target unchanged (bf16 weights, bf16 KV). No edit of mv_common.py / lb_tau.py / tau_eval.py.

Draft names get an optional weight-source suffix '@<src>' (e.g. snapkv4096@w4, vqpt2wL2+r128@w4, exact@w4); without a
suffix the draft uses the target's bf16 weights (bit-identical to the existing runs). A weight source is a safetensors
file of dense weights keyed by the HF linear names (model.layers.<l>.{self_attn.{q,k,v,o}_proj, mlp.{gate,up,down}_proj})
- generic: any later quantized checkpoint (e.g. a weight-VQ nested prefix) can be dumped to the same layout. Norms,
embeddings and lm_head stay the target's. Only the draft's own forward uses the source: the context KV the draft reads is
still the target's (bf16-weight) KV in the draft's KV format; the draft's in-round K/V come from the source weights.

Mechanism (restructure step 2c, 2026-12-03): the '@<src>' suffix is part of the draft grammar of specrq/tau/views.py and
specrq.tau.tfpass runs a draft's forward through specrq.tau.wsrc.draft_layer (the target layer, or one shared GPU "shadow"
decoder layer loaded with layer l's source weights, cast to bf16, ~0.44 GB, and the target's norms; the source file is
mmapped (CPU, page cache), one H2D copy per (layer, sample) and source). patch() only registers V12_TAGS formats and the
V12_WSRC sources. The pre-2c mechanism (tau_eval.tf_pass re-executed from its source with two edited lines, so that
_draft_layer can be swapped, e.g. by v13_tau's LRU pool) is kept frozen in v12_w4_legacy.py for v13 / v15_mix / v16 /
v17 / lutq_tau.

Usage:
  prep (once, GPU): python experiments/26_magicvq/v12_w4.py --prep_int4 MARLIN_CKPT OUT.safetensors
  run : V12_WSRC="w4=OUT.safetensors" V12_TAGS="e2enkl_w10" python experiments/26_magicvq/v12_w4.py lb_tau.py <args>
        (or tau_eval.py <args>); draft names may carry @w4. A source path ':target' feeds the target's own weights
        through the shadow layer (hook check: such drafts must equal the plain ones bit for bit).
"""
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
sys.path.append(REPO)
from specrq.tau import views as TV  # noqa: E402
from specrq.tau import wsrc as WS  # noqa: E402
from specrq.tau.wsrc import LIN, SOURCES, WeightSource, _SHADOW  # noqa: E402,F401  (moved to specrq/tau/wsrc.py)
from specrq.tau.wsrc import draft_layer as _draft_layer  # noqa: E402,F401


def prep_int4(marlin_ckpt, out):
    """Dequantize the Marlin INT4 checkpoint (E4) to dense fp16 with the same kernel-based routine as
    experiments/13_int4_marlin/eval_quality.py (int4dense): W = (q - 8) * s, bitwise deterministic."""
    sys.path.insert(0, os.path.join(REPO, "experiments", "13_int4_marlin"))
    from eval_quality import dequant_marlin
    from safetensors.torch import save_file
    pk = torch.load(marlin_ckpt, map_location="cpu", mmap=True)
    names = sorted({k[:-2] for k in pk if k.endswith(".B")})
    assert len(names) == 7 * 32, len(names)
    sd = {}
    for n in names:
        sd[n] = dequant_marlin(pk[n + ".B"], pk[n + ".s"], "cuda").cpu()
    os.makedirs(os.path.dirname(out), exist_ok=True)
    save_file(sd, out, metadata={"src": marlin_ckpt, "format": "dense fp16 [N, K] = (q - 8) * s (Marlin INT4 g128)"})
    print("wrote", out, len(sd), sum(t.numel() for t in sd.values()) / 1e9, "G params", flush=True)


def patch():
    """V12_TAGS ('p'-format codebook tags, as v10_tau.py) and V12_WSRC ('w4=<file>,id=:target') into the specrq.tau
    registries; returns the tau_eval module (old API)."""
    for t in os.environ.get("V12_TAGS", "").split():
        TV.register_tag(t)
    WS.register(os.environ.get("V12_WSRC", ""))
    import tau_eval as TE
    return TE


def main():
    import specrq.attn
    specrq.attn.load_plugins()  # strips --attn_module before argv[1] is read (lb_tau / tau_eval: no-op after this)
    if sys.argv[1] == "--prep_int4":
        return prep_int4(sys.argv[2], sys.argv[3])
    TE = patch()
    script = sys.argv[1]
    sys.argv = [os.path.join(HERE, script)] + sys.argv[2:]
    if script == "tau_eval.py":
        TE.main()
    elif script == "lb_tau.py":
        import lb_tau
        lb_tau.main()
    else:
        raise ValueError(script)


if __name__ == "__main__":
    main()
