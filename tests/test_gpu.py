"""GPU checks: the VQ attention kernel build + selftest, and the quick start with the example plug-in backend.
Select with `pytest -m gpu` on an otherwise idle GPU (CUDA_VISIBLE_DEVICES=<id>)."""
import re
import sys
from pathlib import Path

import pytest

from conftest import need_gpu, need_path, run


@pytest.mark.gpu
@pytest.mark.bundle
def test_vqb_kernel_selftest():
    need_gpu()
    from specrq import paths as SP
    need_path(Path(SP.get("cb_dir"), "cb_h4o4.pt"), "bundle codebook cb_h4o4.pt")
    from specrq.attn import vqb
    r = vqb.selftest()  # first call builds the kernel for this GPU (a few minutes)
    assert r["pass"], r


@pytest.mark.gpu
@pytest.mark.model
@pytest.mark.bundle
def test_quickstart_example_backend():
    """examples/quickstart.py with the plug-in examples/attn_recent.py runs inside the CUDA-graph spec-dec loop and gives
    a plausible tau (a broken draft attention lowers tau toward 1; the output cannot show it, since the verify keeps the
    target's tokens). Output vs AR is printed, not asserted: it can first differ at a bf16 near-tie of the target (verify
    with gamma + 1 rows vs the 1-row AR step, configs/specdec_rules.md), and where depends on the kernel splits the
    loop tunes by timing (seen: token 27 or 50 of the 2k prompt, built-in drafts alike)."""
    need_gpu()
    from specrq import paths as SP
    need_path(Path(SP.get("model"), "config.json"), "model (paths.model)")
    need_path(Path(SP.get("e2e_real"), "prompts_pg19_ctx8192.json"), "bundle prompts")
    rc, out, _ = run([sys.executable, "examples/quickstart.py", "--attn_module", "examples/attn_recent.py",
                      "--ctx", "2048", "--gen", "64", "--configs", "ar", "recent512:3", "stream512:3"], 1800)
    assert rc == 0, out[-4000:]
    rows = {r[0]: (float(r[1]), r[2]) for r in
            re.findall(r"^\[(\S+)\] .*tau ([0-9.]+), first divergence vs AR: (\w+)", out, re.M)}
    print(rows)
    assert set(rows) == {"recent512:3", "stream512:3"}, out[-4000:]
    assert 2.0 <= rows["recent512:3"][0] <= 4.0, rows  # gamma 3: at most 4 tokens per round
