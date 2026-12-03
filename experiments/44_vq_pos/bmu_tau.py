"""E7 long context: tau of VQ drafts with BLOCK-MEAN K (and optionally V) centering, fake-quant (no kernel change).

Diagnosis (pos_shift.py): the post-RoPE K codebooks were trained at positions <= 32k; at 64k-128k the slowly rotating
RoPE channels (wavelength >= 8k) take angles never seen and the attention-output error grows (layer 14: x1.6 at 114k).
Fix tested here: per block of N positions (and per kv-head and channel) the block's mean of K replaces the stored global
mean mu in the channel standardisation, i.e. code (x - m_b) / sd with the SAME codebook and decode y * sd + m_b.
The kernel cost is one q . m_b per (query, block) (score) and one sum of p over the block times m_b for V (output); not
implemented in any kernel yet - this script only measures tau.

Block means come from the context the draft encodes (tau_eval / lb_tau encode positions [0, Tt) once per layer; the
last block may include the <= gen teacher-forced generated tokens - a real decode freezes the prefill mean). Sinks
(keep_first) stay exact. Only drafts with an exact recent window (+r<R>, R > 0) are supported: their in-round tokens are
bf16, so quant() (the in-round encoder, global mean) is never called for them (asserted).

Format grammar: env E44_BMU="<tag>:<N>:<sides>[:s] ..." registers format 'p<tag>b<N><sides lower>' (e.g. e2enkl_w10:4096:K ->
'pe2enkl_w10b4096k'; sides K, V or KV; ':s' = block-NORMALISED, block mean AND block sd per channel replace the
global ones, format suffix 's', e.g. e2enkl_w10:128:KV:s -> 'pe2enkl_w10b128kvs'; side info = 2 bf16 per channel per
block = 32 / N bit/elem, i.e. 2.25 bit/elem at N = 128 with the 2-stage codebook, as KIVI-2 g128) on the codebook cb_d8K256x2_post_cn_<tag>.pt (else cb_<tag>.pt, e.g. tag km_P12 from 50_vq_cbspace/export_cb.py). Draft names as usual:
vqpe2enkl_w10b4096kL2+r128@w4. Runs on top of v12_w4 (INT4 draft weights '@w4', V12_TAGS for the plain formats).
E44_CLUS="1024 4096": cluster-summary formats clus<K> (ClusQuant; draft names vqclus4096L1+r128@w4, or the SnapKV hybrid
  hyb2048clus2048L1 = SnapKV-selected 2048 tokens bf16 + every other token summarised by 2048 clusters).
E44_KIVI_POST=1: KIVI drafts (kivi<b>g<g>+r<R>) quantize post-RoPE K, as KIVI / our kivi_attn kernel store it.
E11_PX="<tag>:<N>:<sides>:<mode> ..." (opt-in, e11px; precision emulation of the C1 Level 4 kernel axes, vqgen_l4.cuh CB8):
  registers format 'p<tag>b<N><sides lower><mode>' = the block-mean format of E44_BMU (same codebook, same codes) with
  mode cb8: the DECODE codebook rounded to e4m3 with one power-of-two scale per (layer, side, kv-head) over all stages,
    2^(ceil(log2 amax) - 4) (the kernel's CB8 tables; encoding still uses the unrounded codebook, as the kernel's codes);
  mode cb8q8: cb8, and in the QK^T codebook term u = q sd_K in e4m3 with a per-(query, q-head) scale amax / 448 (CB8 2):
    score = q~ . K_vq + (q - q~) . m_b on coded positions (q~ = e4m3(u) / sd_K; the block-mean term and the exact sinks /
    recent window keep the exact q), via a patched tau_eval.attend.
  ACC16 (f16 P . V accumulation) is not emulated. Draft names: vqph4o4b128kvcb8L1+r128 etc.
Tasks: lb_tau task names, plus 'e2e:<name>' = prompts from <OUTROOT>/e2e_real/prompts_<name>_ctx<ctx>.json.
Restructure step 2c (2026-12-03): BlockMuQuant, ClusQuant (kmeans), the e11px quantizers (fp8_cb, px_quantizer,
PxBlockMuQuant, the cb8q8 attend) and KIVI post-RoPE moved to specrq/tau (quant.py, attend.py, views.py) and are
re-exported here; patch() registers the env formats in the specrq.tau.views registry (no monkeypatching of mv_common /
tau_eval any more) and keeps the 'e2e:<name>' task of lb_tasks.lb_prompts. The same names also resolve without E44_BMU
through the e2e backend registry (vqp<tag>b128kvL1+r<R> -> specrq.attn.vqb.VQB.reference_kv).
Usage: E44_BMU="e2enkl_w10:4096:K e2enkl_w10:4096:KV" V12_TAGS="e2enkl_w10" V12_WSRC="w4=<int4 dense safetensors>" \
       python experiments/44_vq_pos/bmu_tau.py lb_tau.py --ctx 131072 --tasks syn_quote --drafts \
       vqpe2enkl_w10L2+r128@w4 vqpe2enkl_w10b4096kL2+r128@w4 ...
       python experiments/44_vq_pos/bmu_tau.py --selftest   (CPU identity / round-trip checks)
"""
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
MV = os.path.join(HERE, "..", "26_magicvq")
sys.path.insert(0, MV)
sys.path.append(os.path.abspath(os.path.join(HERE, "..", "..")))  # repo root
from specrq import paths as SP  # noqa: E402  (configs/defaults.toml [paths])
from specrq.tau import views as TV  # noqa: E402
from specrq.vq.norm import block_means, block_sds  # noqa: E402,F401  (moved here from this file)
# moved to specrq/tau (restructure step 2c, 2026-12-03); re-exported unchanged
from specrq.tau.attend import PXQ, px_info  # noqa: E402,F401
from specrq.tau.attend import attend_px as _attend_px  # noqa: E402,F401
from specrq.tau.quant import BlockMuQuant, ClusQuant, PxBlockMuQuant, fp8_cb, kmeans, px_quantizer  # noqa: E402,F401


# block_means / block_sds moved to specrq/vq/norm.py (restructure step 2a, 2026-12-03); re-exported unchanged.


def patch_kivi_post():
    """E44_KIVI_POST=1: KIVI drafts quantize POST-RoPE K (as KIVI and our kivi_attn kernel store it) instead of the
    pre-RoPE K: specrq.tau.views.kivi_context rotates Kpre with the run's RoPE table, quantizes and rotates back (exact
    inverse up to fp32 rounding), so the pass's rotation yields the quantized post-RoPE K. V unchanged."""
    TV.OPTS["kivi_post"] = True
    print("[bmu] KIVI drafts quantize post-RoPE K", flush=True)


def patch_px_attend():
    """cb8q8 (e11px): the tau pass uses specrq.tau.attend.attend_px when a draft reads a cb8q8 format (views.attend_for)"""
    print("[bmu] e11px: tau_eval.attend patched (cb8q8)", flush=True)


def patch():
    reg = {}
    for item in os.environ.get("E44_BMU", "").split():
        tag, N, sides, *opt = item.split(":")
        assert sides in ("K", "V", "KV") and opt in ([], ["s"]), item
        fmt = TV.register_block(tag, int(N), sides, bool(opt))
        reg[fmt] = (int(N), sides, bool(opt))
    px = {}
    for item in os.environ.get("E11_PX", "").split():  # e11px precision emulation formats (opt-in)
        tag, N, sides, mode = item.split(":")
        assert sides in ("K", "V", "KV") and mode in ("cb8", "cb8q8"), item
        fmt = TV.register_px(tag, int(N), sides, mode)
        reg[fmt] = (int(N), sides, False)
        px[fmt] = mode
    clus = {}
    for k in os.environ.get("E44_CLUS", "").split():  # cluster-summary formats clus<K>
        clus[TV.register_clus(int(k))] = int(k)
    # task 'e2e:<name>' = the e2e_real prompt file <OUTROOT>/e2e_real/prompts_<name>_ctx<ctx>.json (same prompts as the
    # H200 e2e runs: syn_quote / pg19 / ruler_* at 131072, which the lb_tasks haystack builder cannot produce)
    import json
    import lb_tasks
    import mv_common
    base_lb = lb_tasks.lb_prompts

    def lb_prompts(tok, task, ctx, n_cand, min_frac):
        if not task.startswith("e2e:"):
            return base_lb(tok, task, ctx, n_cand, min_frac)
        path = os.path.join(mv_common.OUTROOT, "e2e_real", f"prompts_{task[4:]}_ctx{ctx}.json")
        recs = json.load(open(path))
        assert all(len(r["ids"]) + 256 + 8 <= ctx + 264 for r in recs), path
        return [{"id": r["id"], "ids": r["ids"], "P_file": r.get("P"), "src": path} for r in recs][:n_cand]
    lb_tasks.lb_prompts = lb_prompts  # before lb_tau does 'from lb_tasks import lb_prompts'
    if os.environ.get("E44_KIVI_POST") == "1":
        patch_kivi_post()
    if "cb8q8" in px.values():
        patch_px_attend()
    print("[bmu] formats", reg, "cluster formats", clus, flush=True)
    return reg


def selftest():
    """CPU: (1) one block containing everything with the block mean forced to the global mean == base bit for bit;
    (2) a constant per-block offset added to x is removed exactly by the centering (same codes, recon shifts by it);
    (3) sinks exact."""
    sys.path.insert(0, os.path.join(MV, "..", "25_kvtau"))
    from kvtau_common import KVQuant
    path = SP.get("cb_e2e")
    base = KVQuant(path, dev="cpu")
    l, kv = 14, 0
    g = torch.Generator().manual_seed(0)
    T, H, D = 3000, base.mu[l][kv].shape[0], 128
    x = base.mu[l][kv] + base.sd[l][kv] * torch.randn(1, T, H, D, generator=g)
    q = BlockMuQuant(base, 1024, "K")
    q.keep_first = 16  # as lb_tau / tau_eval set it (SINKS), through the wrapper
    assert base.keep_first == 16
    ref = base.quant_pos(l, kv, x, [1, 2], 0)
    # (1) subtract each block's own mean and add the global one: the wrapper then sees block mean == global mean
    xc = x - block_means(x, 1024, 0, 16) + base.mu[l][kv]
    got = q.quant_pos(l, kv, xc, [1, 2], 0)
    ref_c = base.quant_pos(l, kv, xc, [1, 2], 0)
    e1 = max((got[k] - ref_c[k]).abs().max().item() for k in got)
    # (2) offset per block: recon of x + c_b equals recon of x + c_b with the same residual codes
    c = torch.randn(1, 3, H, D, generator=g) * 3
    off = torch.cat([c[:, i:i + 1].expand(-1, min(1024, T - 1024 * i), -1, -1) for i in range(3)], 1)
    a = q.quant_pos(l, kv, x, [2], 0)[2]
    b = q.quant_pos(l, kv, x + off, [2], 0)[2]
    e2 = (b - a - off)[:, 16:].abs().max().item()
    e3 = (a[:, :16] - x[:, :16]).abs().max().item()
    print(f"selftest: (1) centred input vs base max|d| = {e1:.3e}; (2) per-block offset removed, max|d| = {e2:.3e}; "
          f"(3) sinks exact max|d| = {e3:.3e}; base vs wrapper on raw x differ by {(q.quant_pos(l, kv, x, [2], 0)[2] - ref[2]).abs().mean().item():.3e} (expected > 0)")
    assert e1 < 1e-4 and e2 < 1e-3 and e3 < 1e-5, (e1, e2, e3)
    print("selftest OK")


def selftest_clus():
    """CPU: (1) K >= #tokens -> exact; (2) attention over the replaced tokens == count-weighted attention over the K
    virtual tokens (centroid, cluster-mean V, + log n_c); (3) sinks exact; (4) V before K is refused."""
    g = torch.Generator().manual_seed(0)
    T, H, D = 3000, 2, 128
    x = torch.randn(1, T, H, D, generator=g)
    v = torch.randn(1, T, H, D, generator=g)
    q = ClusQuant(5000); q.keep_first = 16
    e1 = (q.quant_pos(0, 0, x, [1], 0)[1] - x).abs().max().item()
    q.quant_pos(0, 1, v, [1], 0)
    q = ClusQuant(64); q.keep_first = 16
    kh = q.quant_pos(3, 0, x, [1], 0)[1][0]
    a = q._a[3]
    vh = q.quant_pos(3, 1, v, [1], 0)[1][0]
    e2 = 0.0
    for h in range(H):
        qq = torch.randn(D, generator=g) / D ** 0.5
        p = torch.softmax(kh[16:, h] @ qq, 0)
        o_rep = p @ vh[16:, h]
        cnt = torch.bincount(a[h], minlength=64).float()
        C = torch.zeros(64, D).index_add_(0, a[h], kh[16:, h]) / cnt.clamp(min=1)[:, None]
        M = torch.zeros(64, D).index_add_(0, a[h], v[0, 16:, h]) / cnt.clamp(min=1)[:, None]
        keep = cnt > 0
        w = torch.softmax(C[keep] @ qq + cnt[keep].log(), 0)
        e2 = max(e2, (w @ M[keep] - o_rep).abs().max().item())
    e3 = max((kh[:16] - x[0, :16]).abs().max().item(), (vh[:16] - v[0, :16]).abs().max().item())
    try:
        ClusQuant(64).quant_pos(0, 1, v, [1], 0); e4 = False
    except AssertionError:
        e4 = True
    print(f"selftest_clus: (1) K >= T exact {e1:.1e}; (2) replaced-token attention vs virtual-token attention max|d| "
          f"{e2:.2e}; (3) sinks {e3:.1e}; (4) V-before-K refused {e4}")
    assert e1 == 0 and e2 < 1e-5 and e3 == 0 and e4
    print("selftest_clus OK")


def selftest_bnorm():
    """CPU, block-normalised (sd=True): (1) per-block affine x -> c_b + a_b * x (a_b > 0 per channel) gives the same
    codes, i.e. recon(c + a x) = c + a recon(x); (2) sinks exact; (3) a constant channel in a block (sd 0) stays finite;
    (4) sd=False path unchanged (equals BlockMuQuant without sd)."""
    sys.path.insert(0, os.path.join(MV, "..", "25_kvtau"))
    from kvtau_common import KVQuant
    base = KVQuant(SP.get("cb_e2e"), dev="cpu")
    l, kv, N = 14, 0, 128
    g = torch.Generator().manual_seed(1)
    T, H, D = 1000, base.mu[l][kv].shape[0], 128
    x = base.mu[l][kv] + base.sd[l][kv] * torch.randn(1, T, H, D, generator=g)
    q = BlockMuQuant(base, N, "K", sd=True); q.keep_first = 16
    nb = (T + N - 1) // N
    rep = lambda t: torch.cat([t[:, i:i + 1].expand(-1, min(N, T - N * i), -1, -1) for i in range(nb)], 1)
    c = rep(torch.randn(1, nb, H, D, generator=g) * 2)
    a = rep(torch.rand(1, nb, H, D, generator=g) * 3 + 0.2)
    r0 = q.quant_pos(l, kv, x, [1, 2], 0)
    r1 = q.quant_pos(l, kv, c + a * x, [1, 2], 0)
    e1 = max(((r1[k] - c - a * r0[k])[:, N:] / a[:, N:]).abs().max().item() for k in r0)  # first block holds sinks
    e2 = max((r0[k][:, :16] - x[:, :16]).abs().max().item() for k in r0)
    xc = x.clone(); xc[:, 200:300, 0, 5] = 1.7
    e3 = bool(torch.isfinite(q.quant_pos(l, kv, xc, [2], 0)[2]).all())
    qa, qb = BlockMuQuant(base, N, "K"), BlockMuQuant(base, N, "K", sd=False); qa.keep_first = qb.keep_first = 16
    e4 = (qa.quant_pos(l, kv, x, [2], 0)[2] - qb.quant_pos(l, kv, x, [2], 0)[2]).abs().max().item()
    err = lambda r: ((r[2] - x)[:, 16:] ** 2).mean().item() / ((x - base.mu[l][kv])[:, 16:] ** 2).mean().item()
    print(f"selftest_bnorm: (1) per-block affine invariance max|d|/a = {e1:.2e}; (2) sinks {e2:.1e}; (3) finite {e3}; "
          f"(4) sd=False == mean-only {e4:.1e}; rel MSE level 2 (gaussian x): global {err(base.quant_pos(l, kv, x, [2], 0)):.4f}, "
          f"block mean {err(qa.quant_pos(l, kv, x, [2], 0)):.4f}, block mean+sd {err(r0):.4f}")
    assert e1 < 1e-3 and e2 == 0 and e3 and e4 == 0, (e1, e2, e3, e4)
    print("selftest_bnorm OK")


def main():
    import specrq.attn
    specrq.attn.load_plugins()  # user backends (env SR_ATTN_MODULES / --attn_module FILE), before argv is read
    if sys.argv[1:] == ["--selftest"]:
        selftest_clus()
        selftest_bnorm()
        return selftest()
    patch()
    import v12_w4
    v12_w4.main()


if __name__ == "__main__":
    main()
