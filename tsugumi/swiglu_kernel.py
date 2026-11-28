"""Fused SwiGLU for the MLP (kernels/swiglu_*.cpp): OUT = silu(G) * U for the first K columns, written straight into
the down projection's input layout.

G / U are the gate / up matmul outputs (L1 width-sharded over the matmul's 40 cores, N padded to Np >= K). Replaces
multiply(silu) on those 40 cores + to interleaved + slice to K + to the down projection's width-sharded input (4 ops,
~33 us per layer on a P150A): the K tiles are spread over `ncores` cores, each reading its tiles by index over the NoC.
"""
import os

import ttnn

KDIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "kernels")


class SwiGLUKernel:
    def __init__(self, dev, K, out_mem, ncores=None, batch=4, approx=False):
        self.approx = approx
        self.dev, self.kt, self.out_mem, self.B = dev, K // 32, out_mem, batch
        self.K = K
        grid = dev.compute_with_storage_grid_size()
        n = min(ncores or grid.x * grid.y, self.kt)
        per = -(-self.kt // n)
        self.ranges = [(i * per, min((i + 1) * per, self.kt)) for i in range(n) if i * per < self.kt]
        self.coords = [(i % grid.x, i // grid.x) for i in range(len(self.ranges))]
        c = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(x, y), ttnn.CoreCoord(x, y)) for x, y in self.coords])
        self.cores = c
        cb = lambda i, n: ttnn.CBDescriptor(total_size=n * 2048, core_ranges=c, format_descriptors=[
            ttnn.CBFormatDescriptor(buffer_index=i, data_format=ttnn.bfloat16, page_size=2048)])
        self.cbs = [cb(0, 2 * batch), cb(1, 2 * batch), cb(16, 2 * batch)]

    def __call__(self, G, U):
        out = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, 32, self.K]), ttnn.bfloat16, ttnn.TILE_LAYOUT, self.dev,
                                             self.out_mem)
        r_ct = [self.B] + ttnn.TensorAccessorArgs(G).get_compile_time_args() + \
            ttnn.TensorAccessorArgs(U).get_compile_time_args()
        w_ct = ttnn.TensorAccessorArgs(out).get_compile_time_args()
        ga, ua, oa = G.buffer_address(), U.buffer_address(), out.buffer_address()
        r_rt = [((x, y), [ga, ua, t0, t1]) for (x, y), (t0, t1) in zip(self.coords, self.ranges)]
        w_rt = [((x, y), [oa, t0, t1]) for (x, y), (t0, t1) in zip(self.coords, self.ranges)]
        c_rt = [((x, y), [t1 - t0]) for (x, y), (t0, t1) in zip(self.coords, self.ranges)]
        cc = ttnn.ComputeConfigDescriptor()
        cc.math_approx_mode = self.approx
        K = lambda src, ct, rt, cfg: ttnn.KernelDescriptor(
            kernel_source=os.path.join(KDIR, src), source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=self.cores, compile_time_args=ct, runtime_args=rt, config=cfg)
        prog = ttnn.ProgramDescriptor(kernels=[
            K("swiglu_reader.cpp", r_ct, r_rt, ttnn.ReaderConfigDescriptor()),
            K("swiglu_writer.cpp", w_ct, w_rt, ttnn.WriterConfigDescriptor()),
            K("swiglu_compute.cpp", [], c_rt, cc),
        ], cbs=self.cbs)
        ttnn.generic_op([G, U, out], prog)
        return out
