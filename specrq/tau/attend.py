"""fp32 multi-part attention of the teacher-forced tau pass (target and drafts use the same arithmetic).

  attend(q, parts, extra)     moved from experiments/26_magicvq/mv_common.py (restructure step 2c), unchanged
  attend_px(q, parts, extra)  the e11px cb8q8 variant (moved from experiments/44_vq_pos/bmu_tau.py patch_px_attend):
                              on a part whose K tensor was registered in PXQ by quant.PxBlockMuQuant, the codebook term of
                              the score uses q rounded to e4m3 (q~ = e4m3(q sd_K) / sd_K) and the block-mean term the exact
                              q; every other part (and every part when nothing is registered) goes through attend.
A part is (K [Tk, Hkv, D] fp32 post-RoPE, V [Tk, Hkv, D] fp32, mask(i0, i1) -> bool [i1 - i0, Tk] allowed[, topk]);
extra = (Ke [m, Nq, Hkv, D], Ve, valid [m, Nq]) the per-query in-round keys. q [Nq, H, D] fp32, RoPE'd and scaled.
"""
from __future__ import annotations

import torch


def attend(q, parts, extra=None, qchunk=64):
    """q [Nq, H, D] fp32 (RoPE'd, scaled). parts: list of (K [Tk, Hkv, D] fp32 post-RoPE, V [Tk, Hkv, D] fp32,
    mask(i0, i1) -> bool [i1 - i0, Tk] allowed[, topk: keep only the k largest allowed scores per query head]). extra: (Ke [m, Nq, Hkv, D], Ve, valid [m, Nq] bool) per-query keys
    (in-round). Returns [Nq, H, D] fp32."""
    Nq, H, D = q.shape
    Hkv = parts[0][0].shape[1]
    Gq = H // Hkv
    out = torch.empty_like(q)
    if any(len(p) > 3 for p in parts):
        qchunk = min(qchunk, 16)  # topk values / indices of the full score rows
    Kt = [p[0].permute(1, 2, 0) for p in parts]  # [Hkv, D, Tk]
    Vt = [p[1].permute(1, 0, 2) for p in parts]  # [Hkv, Tk, D]
    for i0 in range(0, Nq, qchunk):
        i1 = min(Nq, i0 + qchunk)
        n = i1 - i0
        qq = q[i0:i1].view(n, Hkv, Gq, D).permute(1, 2, 0, 3).reshape(Hkv, Gq * n, D)
        ss = []
        for part, kt in zip(parts, Kt):
            mf = part[2]
            s = torch.bmm(qq, kt).view(Hkv, Gq, n, -1)
            s.masked_fill_(~mf(i0, i1)[None, None], float("-inf"))
            if len(part) > 3 and part[3] < s.shape[-1]:
                thr = s.topk(part[3], -1).values[..., -1:]
                s.masked_fill_(s < thr, float("-inf"))
            ss.append(s)
        if extra is not None:
            Ke, Ve, valid = extra
            ke = Ke[:, i0:i1].permute(2, 1, 0, 3)  # [Hkv, n, m, D]
            se = torch.einsum("hgnd,hnmd->hgnm", qq.view(Hkv, Gq, n, D), ke)
            se.masked_fill_(~valid[:, i0:i1].t()[None, None], float("-inf"))
            ss.append(se)
        mx = torch.stack([s.amax(-1) for s in ss], -1).amax(-1, keepdim=True)  # [Hkv,Gq,n,1]
        ps = [torch.exp(s - mx) for s in ss]
        den = sum(p.sum(-1, keepdim=True) for p in ps)
        o = 0
        for p, vt in zip(ps[:len(parts)], Vt):
            o = o + torch.bmm(p.view(Hkv, Gq * n, -1), vt).view(Hkv, Gq, n, D)
        if extra is not None:
            ve = Ve[:, i0:i1].permute(2, 1, 0, 3)  # [Hkv, n, m, D]
            o = o + torch.einsum("hgnm,hnmd->hgnd", ps[-1], ve)
        o = o / den
        out[i0:i1] = o.permute(2, 0, 1, 3).reshape(n, H, D)
    return out


PXQ = []  # cb8q8: (weakref to a VQ K context tensor, info) registered by PxBlockMuQuant.quant_pos


def px_info(Kpart):
    b = Kpart._base if Kpart._base is not None else Kpart
    for wr, info in PXQ:
        if wr() is b:
            return info
    return None


def attend_px(q, parts, extra=None, qchunk=64):
    """attend with the cb8q8 codebook-term q rounding on registered VQ context parts (else unchanged)"""
    infos = [px_info(p[0]) for p in parts]
    if all(i is None for i in infos):
        return attend(q, parts, extra, qchunk)
    Nq, H, D = q.shape
    Hkv = parts[0][0].shape[1]
    Gq = H // Hkv
    out = torch.empty_like(q)
    if any(len(p) > 3 for p in parts):
        qchunk = min(qchunk, 16)
    Kt = [p[0].permute(1, 2, 0) for p in parts]
    Vt = [p[1].permute(1, 0, 2) for p in parts]
    hv = lambda x, n: x.view(n, Hkv, Gq, D).permute(1, 2, 0, 3).reshape(Hkv, Gq * n, D)  # noqa: E731
    for i0 in range(0, Nq, qchunk):
        i1 = min(Nq, i0 + qchunk)
        n = i1 - i0
        qq = hv(q[i0:i1], n)
        ss = []
        for part, kt, info in zip(parts, Kt, infos):
            mf = part[2]
            if info is None:
                s = torch.bmm(qq, kt).view(Hkv, Gq, n, -1)
            else:
                sdh = info["sd"].repeat_interleave(Gq, 0)  # [H, D]
                u = q[i0:i1] * sdh
                sc = (u.abs().amax(-1, keepdim=True) / 448.0).clamp(min=1e-30)
                qt = (u / sc).to(torch.float8_e4m3fn).float() * sc / sdh
                qqt, dq = hv(qt, n), hv(q[i0:i1] - qt, n)
                Tk = kt.shape[-1]
                s = torch.bmm(qqt, kt)
                corr = torch.bmm(dq, info["mbt"]).repeat_interleave(info["N"], -1)[..., :Tk]
                kf = min(info["kf"], Tk)
                if kf:
                    corr[..., :kf] = torch.bmm(dq, kt[..., :kf])  # exact sinks: q~ K + (q - q~) K = q K
                s = (s + corr).view(Hkv, Gq, n, -1)
            s.masked_fill_(~mf(i0, i1)[None, None], float("-inf"))
            if len(part) > 3 and part[3] < s.shape[-1]:
                thr = s.topk(part[3], -1).values[..., -1:]
                s.masked_fill_(s < thr, float("-inf"))
            ss.append(s)
        if extra is not None:
            Ke, Ve, valid = extra
            ke = Ke[:, i0:i1].permute(2, 1, 0, 3)
            se = torch.einsum("hgnd,hnmd->hgnm", qq.view(Hkv, Gq, n, D), ke)
            se.masked_fill_(~valid[:, i0:i1].t()[None, None], float("-inf"))
            ss.append(se)
        mx = torch.stack([s.amax(-1) for s in ss], -1).amax(-1, keepdim=True)
        ps = [torch.exp(s - mx) for s in ss]
        den = sum(p.sum(-1, keepdim=True) for p in ps)
        o = 0
        for p, vt in zip(ps[:len(parts)], Vt):
            o = o + torch.bmm(p.view(Hkv, Gq * n, -1), vt).view(Hkv, Gq, n, D)
        if extra is not None:
            ve = Ve[:, i0:i1].permute(2, 1, 0, 3)
            o = o + torch.einsum("hgnm,hnmd->hgnd", ps[-1], ve)
        o = o / den
        out[i0:i1] = o.permute(2, 0, 1, 3).reshape(n, H, D)
    return out
