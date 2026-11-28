"""Fused SwiGLU kernel vs the current path (multiply(silu) + slice + reshard): values and time on real gate / up
weights of layer 0.  python scripts/test_swiglu.py"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))  # repo root, for `import tsugumi`
import torch
import ttnn

from scripts.profile_batch import timed
from tsugumi.ops import DecodeLinear
from tsugumi.paths import CACHE
from tsugumi.swiglu_kernel import SwiGLUKernel

dev = ttnn.open_device(device_id=0, trace_region_size=128 << 20, l1_small_size=24576)
try:
    c = f"{CACHE}/bfp4/L0.mlp"
    w1 = DecodeLinear(dev, None, ttnn.bfloat4_b, cache_file=c + ".gate", shape=(5120, 17408))
    w3 = DecodeLinear(dev, None, ttnn.bfloat4_b, cache_file=c + ".up", shape=(5120, 17408))
    w2 = DecodeLinear(dev, None, ttnn.bfloat4_b, cache_file=c + ".down", shape=(17408, 5120))
    x = ttnn.from_torch(torch.randn(1, 1, 32, 5120) * 0.5, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev,
                        memory_config=w1.xmem)
    g, u = w1(x, out_mem=None), w3(x, out_mem=None)
    L1 = ttnn.L1_MEMORY_CONFIG

    def old():
        h = ttnn.multiply(g, u, input_tensor_a_activations=[ttnn.UnaryOpType.SILU],
                          memory_config=ttnn.L1_WIDTH_SHARDED_MEMORY_CONFIG)
        h2 = ttnn.slice(ttnn.to_memory_config(h, L1), (0, 0, 0, 0), (1, 1, 32, w2.K), memory_config=L1)
        ttnn.deallocate(h)
        h3 = ttnn.to_memory_config(h2, w2.xmem)
        ttnn.deallocate(h2)
        return h3
    ref = ttnn.to_torch(old()).float()
    gt, ut = ttnn.to_torch(g).float()[..., :w2.K], ttnn.to_torch(u).float()[..., :w2.K]
    exact = torch.nn.functional.silu(gt) * ut
    for nc, ap in ((32, False), (48, False), (64, False), (48, True)):
        k = SwiGLUKernel(dev, w2.K, w2.xmem, ncores=nc, approx=ap)
        o = k(g, u)
        assert o.memory_config() == w2.xmem
        got = ttnn.to_torch(o).float()
        d = (got - ref).abs().max().item()
        pcc = torch.corrcoef(torch.stack([got.flatten(), exact.flatten()]))[0, 1].item()
        t = timed(dev, lambda: ttnn.deallocate(k(g, u)))
        print(f"fused, {len(k.ranges)} cores{' approx' if ap else ''}: {t * 1e6:.1f} us; max |fused - old| {d:.4f}; pcc vs fp32 {pcc:.6f}", flush=True)
    t = timed(dev, lambda: ttnn.deallocate(old()))
    pcc = torch.corrcoef(torch.stack([ref.flatten(), exact.flatten()]))[0, 1].item()
    print(f"old path (4 ops): {t * 1e6:.1f} us; pcc vs fp32 {pcc:.6f}")
    y_old = ttnn.to_torch(w2(old(), out_mem=L1)).float()
    y_new = ttnn.to_torch(w2(SwiGLUKernel(dev, w2.K, w2.xmem)(g, u), out_mem=L1)).float()
    print(f"down projection of both: pcc {torch.corrcoef(torch.stack([y_old.flatten(), y_new.flatten()]))[0, 1]:.6f}")
finally:
    ttnn.close_device(dev)
