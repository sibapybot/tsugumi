"""Fused GDN front end (kernels/gdn_front_*.cpp, gdn_ab_*.cpp) vs the separate ops (GDNDecode._front_ops), on layer 0's
real weights: conv output, decay / beta, the updated conv history (Hc) and previous block (Bp); then the time of both.
  python scripts/test_gdn_front.py"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))  # repo root, for `import tsugumi`
import json
import os
import types

import torch
import ttnn

from scripts.profile_batch import timed
from tsugumi.batch import BatchMode
from tsugumi.gdn import GDNDecode, GDNWeights
from tsugumi.model import LM_PREFIX, LazySD, SpecShared
from tsugumi.paths import CACHE, MODEL


def pcc(a, b):
    return torch.corrcoef(torch.stack([a.flatten().float(), b.flatten().float()]))[0, 1].item()


def main():
    cfg = json.load(open(os.path.join(MODEL, "config.json")))
    cfg = cfg.get("text_config", cfg)
    sd = LazySD(MODEL)
    dev = ttnn.open_device(device_id=0, trace_region_size=128 << 20, l1_small_size=24576)
    try:
        m = GDNDecode(dev, GDNWeights(sd, LM_PREFIX + "layers.0.linear_attn."), cfg, wdtype=ttnn.bfloat4_b,
                      out_dtype=ttnn.bfloat4_b, cache_prefix=f"{CACHE}/bfp4/L0.gdn")
        assert m.front is not None
        m.init_spec(4)
        bf = lambda t: ttnn.from_torch(t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
        ck = ttnn.WormholeComputeKernelConfig(math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False,
                                              fp32_dest_acc_en=True, packer_l1_acc=False)
        fake = types.SimpleNamespace(seg=4)
        fake._row = lambda u, k: BatchMode._row(fake, u, k)
        cases = [("single T=4, a=2", SpecShared.hist_matrix(2), [SpecShared.shift_matrix(4, j) for j in range(4)]),
                 ("single T=32 (prefill), a=4", SpecShared.hist_matrix(4), [SpecShared.shift_matrix(32, j) for j in range(4)]),
                 ("8 lanes, a = 0..4", BatchMode.hist_matrix(fake, [0, 1, 2, 3, 4, 1, 2, 3]),
                  [BatchMode.shift_matrix(fake, 8, j) for j in range(4)])]
        torch.manual_seed(0)
        for name, H, S in cases:
            sh = types.SimpleNamespace(m_hist=bf(H), m_shift=[bf(x) for x in S], m_shift_all=bf(torch.cat(S, -1)),
                                       sel_ck=ck)
            y_h = torch.randn(1, 1, 32, m.w_in.Np) * 1.5
            y = ttnn.from_torch(y_h, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev,
                                memory_config=ttnn.L1_MEMORY_CONFIG)
            hc0, bp0 = torch.randn(1, 1, 32, m.qkv_dim), torch.randn(1, 1, 32, m.qkv_dim)
            res = []
            for fused in (False, True):
                for t, v in ((m.Hc, hc0), (m.Bp, bp0)):
                    ttnn.copy_host_to_device_tensor(ttnn.from_torch(v, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT), t)
                if fused:
                    X, GE, BE = m.front(y, m.Hc, m.Bp, sh.m_hist, sh.m_shift_all, m.taps_full, m.ab_bias_full,
                                        m.ab_coef_full)
                else:
                    X, GE, BE = m._front_ops(y, sh, m.Hc, m.Bp)
                res.append([ttnn.to_torch(t).float() for t in (X, GE, BE, m.Hc, m.Bp)])
            (x0, g0, b0, h0, p0), (x1, g1, b1, h1, p1) = res
            g0, g1, b0, b1 = g0[..., :48], g1[..., :48], b0[..., 48:96], b1[..., 48:96]
            yb = ttnn.to_torch(y).float()[..., :m.qkv_dim]
            bad = (p0 != p1).any(-2).flatten().nonzero().flatten()
            print(f"   Bp: old == y {torch.equal(p0, yb)}, fused == y {torch.equal(p1, yb)}, "
                  f"mismatched columns {len(bad)} (first {bad[:4].tolist()}), max diff {(p0 - p1).abs().max():.4g}")
            print(f"{name}: conv pcc {pcc(x0, x1):.6f} max diff {(x0 - x1).abs().max():.4f} | "
                  f"decay pcc {pcc(g0, g1):.7f} | beta pcc {pcc(b0, b1):.7f} | "
                  f"Hc equal {torch.equal(h0, h1)} | Bp equal {torch.equal(p0, p1)}", flush=True)
        t_old = timed(dev, lambda: [ttnn.deallocate(t) for t in m._front_ops(y, sh, m.Hc, m.Bp)])
        t_new = timed(dev, lambda: [ttnn.deallocate(t) for t in m.front(
            y, m.Hc, m.Bp, sh.m_hist, sh.m_shift_all, m.taps_full, m.ab_bias_full, m.ab_coef_full)])
        print(f"time per layer: separate ops {t_old * 1e6:.1f} us, fused {t_new * 1e6:.1f} us "
              f"(x48 layers: {t_old * 48e3:.2f} -> {t_new * 48e3:.2f} ms)")
    finally:
        ttnn.close_device(dev)


if __name__ == "__main__":
    main()
