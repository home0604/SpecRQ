"""framework imports, backend registry, driver --help, and the benchmarks/ wrappers' --help identity (repo + env)."""
import sys

import pytest

from conftest import run

DRIVERS = [["experiments/26_magicvq/e2e_vqb.py"], ["experiments/44_vq_pos/bmu_tau.py", "lb_tau.py"],
           ["experiments/26_magicvq/rqd_e2e.py"], ["experiments/50_vq_cbspace/l4.py"]]
WRAPPERS = [(["benchmarks/e2e_throughput.py"], DRIVERS[0]), (["benchmarks/tau.py"], DRIVERS[1]),
            (["benchmarks/kernel_search.py"], DRIVERS[3]),
            (["benchmarks/train_codebook.py", "finetune"], DRIVERS[2]),
            (["benchmarks/train_codebook.py", "kmeans"], ["experiments/50_vq_cbspace/cb_quality.py"])]


def test_framework_imports():
    import specrq.attn as A
    import specrq.eval  # noqa: F401
    import specrq.space  # noqa: F401
    import specrq.specdec.loop  # noqa: F401
    import specrq.specdec.model  # noqa: F401
    import specrq.tau.gen  # noqa: F401
    import specrq.tau.tfpass  # noqa: F401
    import specrq.tau.views  # noqa: F401
    import specrq.tau.walk  # noqa: F401
    import specrq.train.e2e  # noqa: F401
    import specrq.train.kmeans  # noqa: F401
    names = [c.__name__ for c in A.backends()]
    assert {"FullAttention", "Selection", "Hybrid", "RQDraft", "VQB"} <= set(names), names
    for n, cls in (("ar", "FullAttention"), ("stream512", "Selection"), ("snapkv4096", "Selection"),
                   ("snapkvc4096", "CompactSelection"), ("vqph4o4b128kvL1+r128", "VQB")):
        assert A.lookup(n).__name__ == cls, n
    assert A.lookup("snapkvc4096").reference_kv("snapkvc4096") == "snapkv4096"  # same tau view as snapkv4096


@pytest.mark.parametrize("cmd", DRIVERS, ids=lambda c: " ".join(c))
def test_driver_help(cmd):
    rc, out, _ = run([sys.executable, *cmd, "--help"], 300)
    assert rc == 0 and "usage:" in out, out[-2000:]


@pytest.mark.parametrize("wrapper,driver", WRAPPERS, ids=lambda c: " ".join(c))
def test_wrapper_help_identical(wrapper, driver):
    """benchmarks/<x>.py --help = a short header + the wrapped driver's --help, unchanged"""
    rc1, ref, _ = run([sys.executable, *driver, "--help"], 300)
    rc2, got, _ = run([sys.executable, *wrapper, "--help"], 300)
    assert rc1 == 0 and rc2 == 0
    assert got.endswith(ref) and got.startswith("["), got[:300]
