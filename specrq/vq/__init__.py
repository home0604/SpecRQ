"""specrq.vq: the model-independent KV vector-quantisation core (restructure step 2a, 2026-12-03).

  format : the 'p'-format codebook file (keys, load, per-layer d / bits, codebook bytes, p_dict)
  layout : HF <-> Meta channel permutation (to_layout / from_layout)
  norm   : per-channel standardisation, block means / block sds with the sink skip
  codec  : greedy residual nearest-codeword encode (encode_stages), gather / decode, sub-vector split (per_pos or
           shared), quant_levels (= the fake-quant of KVQuant.quant), pg_expand (position-group -> per-position tables)
  mix    : per-layer mixes of two files (plain and zero-padded stages)
torch + stdlib only; never imports experiments/. The old locations re-export these names unchanged:
  experiments/25_kvtau/kvtau_common.py  to_layout, from_layout, encode_stages, gather_cb (KVQuant uses quant_levels)
  experiments/44_vq_pos/bmu_tau.py      block_means, block_sds
  experiments/50_vq_cbspace/export_cb.py pg_expand;  mix_cb.py uses specrq.vq.mix;  l4.py encode_stages
  experiments/26_magicvq/mv_common.py   cb_bytes (wrapper over format.cb_bytes)
"""
from .codec import decode_stages, encode_stages, from_subvec, gather_cb, pg_expand, quant_levels, to_subvec  # noqa: F401
from .format import cb_bytes, layer_bits, layer_d, load, p_dict, stage_bits  # noqa: F401
from .layout import from_layout, to_layout  # noqa: F401
from .norm import block_means, block_sds, destandardize, standardize  # noqa: F401
