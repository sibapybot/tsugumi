"""Device time of one decode verify step (main T=4 trace, MTP fill trace) per weight precision setting, by trace
replay (insensitive to host load); the setting comes from TSUGUMI_PREC_SET (e.g. "gdn_in=bfp8 mlp_down@0-7=bfp8").
  TSUGUMI_PREC_SET="..." python scripts/bench_prec_step.py [ctx=1024]"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))  # repo root, for `import tsugumi`
import sys
import time

import ttnn

import tsugumi.paths as tsugumi_paths
from tsugumi.model import Precision, Qwen35Engine

ctx = int(sys.argv[1]) if len(sys.argv) > 1 else 1024
dev = ttnn.open_device(device_id=0, trace_region_size=512 << 20, l1_small_size=24576)
try:
    prec = Precision("bfp4")
    eng = Qwen35Engine(dev, tsugumi_paths.MODEL, prec, f"{tsugumi_paths.CACHE}/bfp4", max_seq=4096, log=lambda *a: None)
    eng.init_spec(4, mtp=True)
    eng.init_prefill(32)
    eng.capture_all()
    eng.use_T(4)
    eng.pager.ensure(ctx + 8)
    eng.set_inputs_spec([1, 2, 3, 4], ctx, 4)
    tid = eng.spec_traces[4]
    for _ in range(3):
        ttnn.execute_trace(dev, tid, cq_id=0, blocking=True)
    n = 30
    ttnn.synchronize_device(dev)
    t0 = time.perf_counter()
    for _ in range(n):
        ttnn.execute_trace(dev, tid, cq_id=0, blocking=False)
    ttnn.synchronize_device(dev)
    dt = (time.perf_counter() - t0) / n
    print(f"main T=4 step: {dt * 1e3:.2f} ms  | PREC_SET {_os.environ.get('TSUGUMI_PREC_SET', '')!r}", flush=True)
finally:
    ttnn.close_device(dev)
