"""Device time per op of one DFlash2 draft (eager), for the profiler:
  ../llm-bench/qwen38_profiler_python.sh -m tracy -r -p scripts/profile_dflash_ops.py ; summarize_profile.py --segments 1"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))  # repo root, for `import tsugumi`
import os

import ttnn

from tsugumi.dflash import DFlashDrafter
from tsugumi.model import Precision, Qwen35Engine
from tsugumi.paths import CACHE, MODEL

dev = ttnn.open_device(device_id=0, trace_region_size=64 << 20, l1_small_size=24576)
try:
    eng = Qwen35Engine(dev, MODEL, Precision("bfp4"), f"{CACHE}/bfp4", max_seq=4096, n_layers=1, log=lambda *a: None)
    eng.init_spec(4, mtp=True)
    dr = DFlashDrafter(eng, os.path.expanduser("~/models/Qwen3.8-27B-DFlash2"), log=lambda m: None)
    eng.pager.ensure(64)
    for _ in range(2):
        outs = dr.draft_graph()
        for t in outs:
            ttnn.deallocate(t)
    ttnn.synchronize_device(dev)
    ttnn.ReadDeviceProfiler(dev)
    print("[profile] draft", flush=True)
    outs = dr.draft_graph()
    ttnn.synchronize_device(dev)
    ttnn.ReadDeviceProfiler(dev)
finally:
    ttnn.close_device(dev)
