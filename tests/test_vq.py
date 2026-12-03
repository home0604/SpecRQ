"""specrq.vq codec round trips on synthetic data (CPU, repo only)."""
import torch

import specrq.vq as V


def _data():
    g = torch.Generator().manual_seed(0)
    B, T, H, D, d = 2, 300, 4, 128, 4
    x = torch.randn(B, T, H, D, generator=g)
    mu, sd = torch.randn(H, D, generator=g), torch.rand(H, D, generator=g) + 0.5
    return g, x, mu, sd, d


def test_layout_and_standardize():
    _, x, mu, sd, d = _data()
    assert (V.from_layout(V.to_layout(x, "meta"), "meta") - x).abs().max() < 1e-4
    assert (V.destandardize(V.standardize(x, mu, sd), mu, sd) - x).abs().max() < 1e-4
    sv = V.to_subvec(x, d, "hf", mu=mu, sd=sd)
    assert (V.from_subvec(sv, x.shape, d, "hf", mu=mu, sd=sd) - x).abs().max() < 1e-4


def test_block_means():
    _, x, *_ = _data()
    mb = V.block_means(x, 128, skip=16)
    assert (mb[:, 128:256] - x[:, 128:256].mean(1, keepdim=True)).abs().max() < 1e-5
    assert (mb[:, :128] - x[:, 16:128].mean(1, keepdim=True)).abs().max() < 1e-5  # block 0 skips the 16 sinks


def test_encode_decode():
    g, x, mu, sd, d = _data()
    H = x.shape[2]
    r = V.to_subvec(x, d, "hf", mu=mu, sd=sd)[:, :2000].contiguous()
    cb = torch.randn(H, 256, d, generator=g)
    (c,) = V.encode_stages(r, [cb])
    dist = lambda idx: ((r - V.gather_cb(cb, idx)) ** 2).sum(-1)  # noqa: E731
    assert (dist(c) - dist(torch.cdist(r, cb).argmin(-1))).abs().max() <= 1e-4  # nearest codeword == brute force
    cb_exact = r[:, :256].clone()
    (c2,) = V.encode_stages(r[:, :256], [cb_exact])
    assert (V.gather_cb(cb_exact, c2) - r[:, :256]).abs().max() == 0  # codebook containing every vector: exact
    cbs = [torch.randn(H, 256, d, generator=g), 0.3 * torch.randn(H, 256, d, generator=g)]
    codes = V.encode_stages(r, cbs)
    rec1, rec2 = V.decode_stages(cbs[:1], codes[:1], r), V.decode_stages(cbs, codes, r)
    assert ((r - rec2) ** 2).mean() < ((r - rec1) ** 2).mean()  # stage 2 lowers the error
    ql = V.quant_levels(x, cbs, d, "hf", [1, 2], mu=mu, sd=sd)
    assert (V.to_subvec(ql[2], d, "hf", mu=mu, sd=sd)[:, :2000] - rec2).abs().max() < 1e-4
