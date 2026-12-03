"""checks that need the input bundle (results_tables, codebooks) or the model directory; CPU."""
import os
import sys
from pathlib import Path

import pytest

from conftest import need_path, run


@pytest.mark.bundle
def test_eval_selftest():
    res = os.environ.get("SPECRQ_RESULTS")
    if not res or not Path(res, "E11", "fig", "speedup_ar_latest.json").exists():
        pytest.skip("SPECRQ_RESULTS is not set to the bundle's results_tables")
    rc, out, _ = run([sys.executable, "-m", "specrq.eval", "selftest"], 600)
    assert rc == 0 and "selftest PASS" in out, out[-3000:]


@pytest.mark.bundle
def test_tau_selftest():
    from specrq import paths as SP
    need_path(SP.get("cb_e2e"), "paths.cb_e2e (bundle codebook)")
    rc, out, _ = run([sys.executable, "experiments/44_vq_pos/bmu_tau.py", "--selftest"], 900)
    oks = [x for x in out.splitlines() if x.startswith("selftest") and x.endswith(" OK")]
    assert rc == 0 and len(oks) == 3, out[-3000:]


@pytest.mark.model
def test_model_dir():
    import json

    from specrq import paths as SP
    m = Path(SP.get("model"))
    need_path(m / "config.json", "model (paths.model)")
    from transformers import AutoTokenizer
    c = json.load(open(m / "config.json"))
    assert (c["num_hidden_layers"], c["num_key_value_heads"], c["max_position_embeddings"]) == (32, 8, 131072)
    assert len(AutoTokenizer.from_pretrained(str(m))) > 128000
