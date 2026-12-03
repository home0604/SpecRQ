"""Moved to specrq/attn/kern.py (restructure step 2b, 2026-12-03). This file is an ALIAS: importing it returns that
module itself (sys.modules swap), so `import e2e_kern as EK`, EK.<kernel>(...) and flag assignments such as
EK.BF_NUM_STAGES = 3 / EK.LUT_VARIANT = "auto" keep acting on the one module the e2e code uses.
It also hands specrq the paths of the opt-in kernels whose sources stay in experiments:
  P3_DIR / P3_INC  MV_LUT_VARIANT p3 sources (csrc/vqattn_lut_p3*.cu here) + header dir (experiments/32_kernel_tiling/csrc)
  MMA_LOADER       --vq_attn mma / MV_VQ_ATTN: experiments/36_vqattn_struct/s36_ext
"""
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
if str(_HERE.parents[1]) not in sys.path:
    sys.path.insert(0, str(_HERE.parents[1]))

import specrq.attn.kern as _K  # noqa: E402


def _s36():
    sx_dir = _HERE.parent / "36_vqattn_struct"
    if str(sx_dir) not in sys.path:
        sys.path.insert(0, str(sx_dir))
    import s36_ext as SX
    return SX


_K.P3_DIR = str(_HERE / "csrc")
_K.P3_INC = str(_HERE.parent / "32_kernel_tiling" / "csrc")
_K.MMA_LOADER = _s36
sys.modules[__name__] = _K
