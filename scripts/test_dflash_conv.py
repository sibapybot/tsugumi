"""DynConvKernel (kernels/dflash_conv_*.cpp) vs the ttnn-op conv of tsugumi/dflash.py on random inputs.
  python scripts/test_dflash_conv.py"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))  # repo root, for `import tsugumi`
import os

import torch
import ttnn

from scripts.profile_batch import timed
from tsugumi.dflash import H, NG, DFlashDrafter
from tsugumi.model import Precision, Qwen35Engine
from tsugumi.paths import CACHE, MODEL

dev = ttnn.open_device(device_id=0, trace_region_size=128 << 20, l1_small_size=24576)
try:
    eng = Qwen35Engine(dev, MODEL, Precision("bfp4"), f"{CACHE}/bfp4", max_seq=4096, n_layers=1, log=lambda m: None)
    eng.init_spec(4, mtp=True)
    dr = DFlashDrafter(eng, os.path.expanduser("~/models/Qwen3.8-27B-DFlash2"), log=lambda m: None)
    torch.manual_seed(0)
    up = lambda t, mc=ttnn.L1_MEMORY_CONFIG: ttnn.from_torch(t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
                                                              device=dev, memory_config=mc)
    conv = dr.layers[0]["attention_conv"]
    for name, Hin in (("H residual-sharded", up(torch.randn(1, 1, 32, H), eng.resid_mem)),
                      ("H matmul output [32, 5376]", up(torch.randn(1, 1, 32, 5376)))):
        P = up(torch.randn(1, 1, 32, 1536) * 0.3)
        for side in (0, 1):
            dr.fused_conv, fc = None, dr.fused_conv
            ref = ttnn.to_torch(dr._conv_any(Hin, P, side, conv)).float()
            dr.fused_conv = fc
            got = ttnn.to_torch(dr._conv_any(Hin, P, side, conv)).float()
            pcc = torch.corrcoef(torch.stack([ref.flatten(), got.flatten()]))[0, 1].item()
            print(f"{name}, side {side}: pcc {pcc:.6f}, max diff {(ref - got).abs().max():.4f}", flush=True)
    t_new = timed(dev, lambda: ttnn.deallocate(dr._conv_any(Hin, P, 1, conv)))
    dr.fused_conv, fc = None, dr.fused_conv
    t_old = timed(dev, lambda: ttnn.deallocate(dr._conv_any(Hin, P, 1, conv)))
    print(f"conv: ttnn ops {t_old * 1e6:.1f} us, fused {t_new * 1e6:.1f} us (x20 per draft: "
          f"{t_old * 20e3:.2f} -> {t_new * 20e3:.2f} ms)")
finally:
    ttnn.close_device(dev)
