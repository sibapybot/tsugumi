"""DFlash2 drafter for Qwen3.8-27B (z-lab/Qwen3.8-27B-DFlash2, rev 50307d4c): one forward drafts 7 tokens.

The drafter is a 5-layer Qwen3 stack (hidden 5120, 32 q / 8 kv heads of 128, sliding window 2048) that attends to
its own KV of the committed context and to the block [anchor, mask x 7] (not causal). The context K/V of a position
come from the target's hidden states there: the residual stream after target layers 5, 19, 33, 47, 61, concatenated
(25600) -> fc -> hidden_norm -> each layer's k / v projection, k norm, RoPE. Every drafter sublayer is wrapped in a
grouped dynamic convolution over the block rows (2 taps, groups of 16 channels, per-row coefficients from a
projection of the normed input). The 7 proposal rows go through the target's vocabulary head (the MTP draft
vocabulary by default) to top-16 candidates, and a candidate selector (rank-256 predecessor / successor codebooks)
walks one path through them (host).

Device layout (all at 32 rows, the block in rows 0..7): weights as DecodeLinear (bfp8; MLP gate / up bfp4), the
residual stream width-sharded like the target's, the drafter KV paged with the target's page table (its own
[blocks, 8, 64, 128] tensors), K/V rows written with KVWriteKernel and attention through GQAAttention (noncausal).
Positions beyond the committed context hold the last block's rows or garbage; they are rewritten before any read.

Definitions: vLLM's qwen3_dflash(2).py; Tenstorrent port by Lottolabs (context K/V from hidden_norm(fc(features)),
Qwen3 norms with weight w (not 1 + w)). scripts/dflash_accept.py is the torch reference.
"""
import hashlib
import json
import os

import torch
import ttnn
from safetensors import safe_open

from .attn import rope_rot_matrix
from .env import env
from .gqa_attn import GQAAttention
from .kv_kernel import KVWriteKernel
from .ops import DecodeLinear, has_cache

_L1 = ttnn.L1_MEMORY_CONFIG
DRAM = ttnn.DRAM_MEMORY_CONFIG
LAYERS = (5, 19, 33, 47, 61)
H, NH, NKV, HD, B, GS, NG, TOPK, MASK = 5120, 32, 8, 128, 8, 16, 320, 16, 248070
NR = 256  # candidate selector rank
SHA256 = "67fc76d68dc5a9415511a4f394ef744d67510cd20e93b37cc2cc7d28e4bab65c"


class DynConvKernel:
    """The grouped dynamic conv in one program (kernels/dflash_conv_*.cpp): OUT = C_0 * H + C_1 * H[previous row in
    the 8-row block], C_t = P_t @ E + base_t, for one side (0: before the sublayer, 1: after it). H: any [1,1,32,>=H]
    tile tensor (its first H/32 tiles), P: the kernel projection output [1,1,32,>=1280], BASE: [1,1,32,4*H] (side, tap
    major, every row), E: [1,1,32,512] (16 expansion tiles), SH: the shift. Returns [1,1,32,H] in out_mem."""

    def __init__(self, dev, ncores=80):
        self.dev, self.HT = dev, H // 32
        grid = dev.compute_with_storage_grid_size()
        per = -(-self.HT // ncores)
        self.ranges = [(i * per, min((i + 1) * per, self.HT)) for i in range(ncores) if i * per < self.HT]
        self.coords = [(i % grid.x, i // grid.x) for i in range(len(self.ranges))]
        c = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(x, y), ttnn.CoreCoord(x, y)) for x, y in self.coords])
        self.cores = c
        bf = lambda i, k: ttnn.CBDescriptor(total_size=k * 2048, core_ranges=c, format_descriptors=[
            ttnn.CBFormatDescriptor(buffer_index=i, data_format=ttnn.bfloat16, page_size=2048)])
        self.cbs = [bf(0, 2), bf(1, 4), bf(2, 4), bf(3, 16), bf(4, 1), bf(5, 1), bf(16, 2)]
        self.cfg = ttnn.ComputeConfigDescriptor()
        self.cfg.math_fidelity = ttnn.MathFidelity.HiFi4
        self.cfg.fp32_dest_acc_en = True

    def __call__(self, Hin, P, BASE, E, SH, side, out_mem):
        import os as _os
        out = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, 32, H]), ttnn.bfloat16, ttnn.TILE_LAYOUT, self.dev, out_mem)
        ins = [Hin, P, BASE, E, SH]
        r_ct = [side, self.HT] + [a for t in ins for a in ttnn.TensorAccessorArgs(t).get_compile_time_args()]
        ad = [t.buffer_address() for t in ins]
        kd = _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", "kernels")
        K = lambda src, ct, rt, cfg: ttnn.KernelDescriptor(
            kernel_source=_os.path.join(kd, src), source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=self.cores, compile_time_args=ct, runtime_args=rt, config=cfg)
        prog = ttnn.ProgramDescriptor(kernels=[
            K("dflash_conv_reader.cpp", r_ct, [((x, y), ad + [c0, c1]) for (x, y), (c0, c1) in
                                               zip(self.coords, self.ranges)], ttnn.ReaderConfigDescriptor()),
            K("dflash_conv_writer.cpp", ttnn.TensorAccessorArgs(out).get_compile_time_args(),
              [((x, y), [out.buffer_address(), c0, c1]) for (x, y), (c0, c1) in zip(self.coords, self.ranges)],
              ttnn.WriterConfigDescriptor()),
            K("dflash_conv_compute.cpp", [], [((x, y), [c0, c1]) for (x, y), (c0, c1) in zip(self.coords, self.ranges)],
              self.cfg),
        ], cbs=self.cbs)
        ttnn.generic_op(ins + [out], prog)
        return out


class DFlashDrafter:
    def __init__(self, eng, path, check_hash=False, log=print):
        dev = self.dev = eng.dev
        self.eng = eng
        cfg = json.load(open(os.path.join(path, "config.json")))
        dc = cfg["dflash_config"]
        assert tuple(dc["target_layer_ids"]) == LAYERS and dc["block_size"] == B and cfg["hidden_size"] == H
        assert dc["mask_token_id"] == MASK and dc["selector_top_k"] == TOPK and cfg["num_key_value_heads"] == NKV
        st = os.path.join(path, "model.safetensors")
        if check_hash:
            hs = hashlib.sha256()
            with open(st, "rb") as fh:
                for chunk in iter(lambda: fh.read(8 << 20), b""):
                    hs.update(chunk)
            assert hs.hexdigest() == SHA256, "DFlash2 checkpoint differs from the pinned revision"
        f = safe_open(st, "pt")
        g = lambda k: f.get_tensor(k)
        cache = os.path.join(eng.cache_dir, "dflash2_" + SHA256[:12])
        os.makedirs(cache, exist_ok=True)
        wdt = {"bfp8": ttnn.bfloat8_b, "bfp4": ttnn.bfloat4_b}
        mlp_dt = wdt[env("DFLASH_MLP_DTYPE", "bfp4")]  # gate / up
        down_dt = wdt[env("DFLASH_DOWN_DTYPE", "bfp4")]
        # matmul settings measured on the P150A (scripts/mm_sweep.py --dtype bfp8|bfp4 [--fidelity LoFi], dfl_* shapes).
        # The conv projection (N = 1280) is far from the roofline with the defaults (70 -> 26 us, same precision).
        # LoFi (TSUGUMI_DFLASH_LOFI, default 1) for the bfp8 qkv / o (/ down) with one worker per bank: o 59 -> 48 us,
        # bfp8 down 235 -> 191 us. Down in bfp4 (default; 119 us with the default settings). The acceptance of the
        # device drafter is unchanged within noise (scripts/test_dflash.py, 4 sequences: 2.86 / 2.93 / 2.86 tok/step
        # for bfp8 HiFi2 / LoFi / LoFi + bfp4 down).
        lofi = env("DFLASH_LOFI", "1") == "1"
        lo = dict(workers=1, fidelity=ttnn.MathFidelity.LoFi)
        cfg = dict(conv=dict(workers=3, in0_block_w=10, in0_cores=16),
                   qkv=dict(lo, in0_block_w=4, in0_cores=40) if lofi else {},
                   o=dict(lo, in0_block_w=4, in0_cores=8) if lofi else {},
                   down=dict(lo, in0_block_w=4, in0_cores=8) if lofi and down_dt == ttnn.bfloat8_b else {})

        def lin(name, w_out_in, dtype=ttnn.bfloat8_b, kind=None):
            """torch [out, in] -> DecodeLinear (cached; the cache name carries a non-default worker count, which sets
            the column padding)."""
            kw = dict(cfg.get(kind, {}))
            cf = os.path.join(cache, name + (f".w{kw['workers']}" if kw.get("workers") not in (None, 3) else ""))
            out, inp = w_out_in.shape if w_out_in is not None else (None, None)
            w = None if has_cache(cf, dtype) else w_out_in.T.contiguous().to(torch.bfloat16)
            return DecodeLinear(dev, w, dtype, cache_file=cf, shape=(inp, out), name="dflash_" + name, **kw)

        def norm(t):  # Qwen3 RMSNorm weight w, in the engine's sharded-norm layout
            return ttnn.from_torch(t.float().reshape(1, 1, -1, 32).to(torch.bfloat16), dtype=ttnn.bfloat16,
                                   layout=ttnn.ROW_MAJOR_LAYOUT, device=dev)

        tt = lambda t, dt=ttnn.bfloat16: ttnn.from_torch(t.to(torch.float32 if dt == ttnn.float32 else torch.bfloat16),
                                                          dtype=dt, layout=ttnn.TILE_LAYOUT, device=dev)
        rows32 = lambda v: tt(v.float().reshape(1, 1, 1, -1).expand(1, 1, 32, -1).contiguous())
        self.fc = lin("fc", g("fc.weight"))
        self.hidden_norm, self.final_norm = norm(g("hidden_norm.weight")), norm(g("norm.weight"))
        self.layers = []
        for i in range(5):
            p = f"layers.{i}."
            q, k, v = g(p + "self_attn.q_proj.weight"), g(p + "self_attn.k_proj.weight"), g(p + "self_attn.v_proj.weight")
            L = dict(
                in_norm=norm(g(p + "input_layernorm.weight")), post_norm=norm(g(p + "post_attention_layernorm.weight")),
                q_norm=tt(g(p + "self_attn.q_norm.weight").float().reshape(1, HD) * HD**-0.5),  # GQA kernel: q pre-scaled
                k_norm=tt(g(p + "self_attn.k_norm.weight").float().reshape(1, HD)),
                qkv=lin(f"L{i}.qkv", torch.cat([q, k, v]), kind="qkv"), kv=lin(f"L{i}.kv", torch.cat([k, v])),
                o=lin(f"L{i}.o", g(p + "self_attn.o_proj.weight"), kind="o"),
                gate=lin(f"L{i}.gate", g(p + "mlp.gate_proj.weight"), mlp_dt),
                up=lin(f"L{i}.up", g(p + "mlp.up_proj.weight"), mlp_dt),
                down=lin(f"L{i}.down", g(p + "mlp.down_proj.weight"), down_dt, kind="down"),
            )
            for c in ("attention_conv", "mlp_conv"):
                base = g(p + c + ".base_kernel").float()  # [side, tap, H]
                L[c] = dict(proj=lin(f"L{i}.{c}", g(p + c + ".kernel_projection.weight"), kind="conv"),
                            base=[[rows32(base[s, t]) for t in range(2)] for s in range(2)],
                            base_all=rows32(base.reshape(-1)))  # (side, tap) major, for DynConvKernel
            self.layers.append(L)
            log(f"dflash layer {i + 1}/5 loaded")
        # selector (host): codebooks and hidden projection
        self.pred = g("candidate_selector.predecessor_codebook")
        self.succ = g("candidate_selector.successor_codebook")
        self.hproj = lin("hproj", g("candidate_selector.hidden_projection.weight"))  # [5120 -> 256], on the device
        # constants: group -> channel expansion (exact 0/1), the shift to the previous row inside each 8-row block
        E = torch.zeros(NG, H)
        for gi in range(NG):
            E[gi, gi * GS:(gi + 1) * GS] = 1.0
        self.expand = tt(E.view(1, 1, NG, H))
        S = torch.zeros(32, 32)
        for r in range(32):
            if r % B:
                S[r, r - 1] = 1.0
        self.shift = tt(S.view(1, 1, 32, 32))
        E16 = torch.zeros(32, 16 * 32)  # tile k: group columns 2k / 2k+1 -> channels 0..15 / 16..31
        for k in range(16):
            E16[2 * k, k * 32:k * 32 + 16] = 1.0
            E16[2 * k + 1, k * 32 + 16:k * 32 + 32] = 1.0
        self.expand16 = tt(E16.view(1, 1, 32, 512))
        self.fused_conv = DynConvKernel(dev) if env("DFLASH_FUSED_CONV", "1") == "1" else None
        from .swiglu_kernel import SwiGLUKernel
        self.swiglu = SwiGLUKernel(dev, 17408, self.layers[0]["down"].xmem, ncores=48)
        self.P = tt(rope_rot_matrix(HD, HD))
        self.inv_freq = 1.0 / (1e7 ** (torch.arange(0, HD, 2, dtype=torch.float64) / HD))
        self.ck = ttnn.WormholeComputeKernelConfig(math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False,
                                                   fp32_dest_acc_en=True, packer_l1_acc=False)
        # drafter KV, paged with the target's page table
        nb = eng.max_seq // 64
        self.kp = [ttnn.zeros([nb, NKV, 64, HD], dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev) for _ in range(5)]
        self.vp = [ttnn.zeros([nb, NKV, 64, HD], dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev) for _ in range(5)]
        self.kvw = {T: KVWriteKernel(dev, T, NKV, HD, 64, nb, ttnn.bfloat16) for T in (4, 8, 32)}
        self.gqa = GQAAttention(dev, B, NH=NH, NKV=NKV, HD=HD, block_size=64, nblocks=nb, kv_dtype=ttnn.bfloat16,
                                noncausal=True)
        # rows' positions (block: 8; context commits: T). uint32 for the RoPE table lookup (ttnn.embedding); the KV
        # write and attention kernels read the same bits as int32
        self.pos = {T: ttnn.from_torch(torch.zeros(T, dtype=torch.int32), dtype=ttnn.uint32, device=dev)
                    for T in (4, 8, 32)}
        # RoPE cos / sin of every position, looked up on the device: one small upload (the positions) per call
        f = torch.arange(eng.max_seq, dtype=torch.float64)[:, None] * self.inv_freq[None]
        f = torch.cat([f, f], 1)
        rm = lambda t: ttnn.from_torch(t.float().view(1, 1, eng.max_seq, HD).to(torch.bfloat16), dtype=ttnn.bfloat16,
                                       layout=ttnn.ROW_MAJOR_LAYOUT, device=dev, memory_config=DRAM)
        self.cos_tab, self.sin_tab = rm(f.cos()), rm(f.sin())
        self.x_emb = ttnn.from_torch(torch.zeros(1, 1, 32, H), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
                                     device=dev, memory_config=eng.resid_mem)
        # target features (filled by the target's forward_spec: residual after LAYERS, rows = that call's tokens)
        self.feats = {l: ttnn.from_torch(torch.zeros(1, 1, 32, H), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
                                         device=dev, memory_config=DRAM) for l in LAYERS}
        # vocabulary head: the MTP draft vocabulary (bfp4) by default, or the target's full head
        mtp = eng.mtp
        if env("DFLASH_VOCAB", "draft") == "draft" and mtp is not None and mtp.vocab_map is not None:
            self.lm_chunks, self.vocab_map = mtp.lm_chunks, torch.tensor(mtp.vocab_map)
        else:
            self.lm_chunks, self.vocab_map = eng.lm_chunks, None
        self.traces = {}

    # ---------------- host inputs ----------------
    def _rope(self, pos, T):
        """Positions pos .. pos+T-1 of the next commit / draft (the graphs look up cos / sin from them)."""
        ttnn.copy_host_to_device_tensor(
            ttnn.from_torch(torch.arange(pos, pos + T, dtype=torch.int32), dtype=ttnn.uint32), self.pos[T])

    # ---------------- device graph pieces ----------------
    def _lin(self, x, lin, n):
        """DecodeLinear -> [1,1,32,n] interleaved L1 (the padding columns sliced off)."""
        y = lin(x, out_mem=_L1)
        if y.shape[-1] != n:
            y2 = ttnn.slice(y, (0, 0, 0, 0), (1, 1, 32, n), memory_config=_L1)
            ttnn.deallocate(y)
            y = y2
        return y

    def _conv(self, h, P, side, conv):
        """out = (base0 + d0) * h + (base1 + d1) * h[prev row in block], d_t from the projection P (groups x 16)."""
        terms = []
        for t in range(2):
            lo = side * 2 * NG + t * NG
            d = ttnn.slice(P, (0, 0, 0, lo), (1, 1, 32, lo + NG), memory_config=_L1)
            c = ttnn.matmul(d, self.expand, memory_config=_L1, compute_kernel_config=self.ck)
            ttnn.deallocate(d)
            c2 = ttnn.add(c, conv["base"][side][t], memory_config=_L1)
            ttnn.deallocate(c)
            src = h if t == 0 else ttnn.matmul(self.shift, h, memory_config=_L1, compute_kernel_config=self.ck)
            terms.append(ttnn.multiply(c2, src, memory_config=_L1))
            ttnn.deallocate(c2)
            if t:
                ttnn.deallocate(src)
        out = ttnn.add(terms[0], terms[1], memory_config=_L1)
        ttnn.deallocate(terms[0])
        ttnn.deallocate(terms[1])
        return out

    def _heads(self, y, lo, hi, nh, T):
        t = ttnn.slice(y, (0, 0, 0, lo), (1, 1, T, hi), memory_config=_L1)
        return ttnn.reshape(t, (1, T, nh, HD), memory_config=_L1)

    def _cos_sin(self, T):
        """[1, T, 1, HD] cos / sin of the positions in self.pos[T] (device table lookup)."""
        idx = ttnn.reshape(self.pos[T], (1, T))
        return [ttnn.reshape(ttnn.embedding(idx, tab, layout=ttnn.TILE_LAYOUT, memory_config=_L1), (1, T, 1, HD))
                for tab in (self.cos_tab, self.sin_tab)]

    def _rot(self, x, cs):
        cos, sin = cs
        return ttnn.add(ttnn.multiply(x, cos, memory_config=_L1),
                        ttnn.multiply(ttnn.matmul(x, self.P, memory_config=_L1), sin, memory_config=_L1),
                        memory_config=_L1)

    def _write_kv(self, i, k, v, T):
        self.kvw[T](k, v, self.kp[i], self.vp[i], self.pos[T], self.eng.pager.pt1)

    def commit_graph(self, T):
        """Context K/V of the T rows whose target features are in self.feats (positions self.pos[T])."""
        e = self.eng
        cat = ttnn.concat([self.feats[l] for l in LAYERS], dim=-1, memory_config=_L1)  # [32, 25600]
        c = e._to_resid(self.fc(cat, out_mem=_L1))
        ttnn.deallocate(cat)
        cn = e._norm(c, self.hidden_norm)
        ttnn.deallocate(c)
        cs = self._cos_sin(T)
        for i, L in enumerate(self.layers):
            kv = self._lin(cn, L["kv"], 2 * NKV * HD)
            k = self._heads(kv, 0, NKV * HD, NKV, T)
            v = self._heads(kv, NKV * HD, 2 * NKV * HD, NKV, T)
            ttnn.deallocate(kv)
            k = self._rot(ttnn.rms_norm(k, weight=L["k_norm"], epsilon=1e-6, memory_config=_L1), cs)
            self._write_kv(i, k, v, T)
            ttnn.deallocate(k)
            ttnn.deallocate(v)
        ttnn.deallocate(cn)
        for t in cs:
            ttnn.deallocate(t)

    def _conv_any(self, h, P, side, conv):
        """Dynamic conv, output in the residual layout: the fused kernel, or the ttnn ops (TSUGUMI_DFLASH_FUSED_CONV=0)."""
        e = self.eng
        if self.fused_conv is not None:
            return self.fused_conv(h, P, conv["base_all"], self.expand16, self.shift, side, e.resid_mem)
        hi = ttnn.to_memory_config(h, _L1) if h.memory_config().is_sharded() else h
        if hi.shape[-1] != H:
            hs = ttnn.slice(hi, (0, 0, 0, 0), (1, 1, 32, H), memory_config=_L1)
        else:
            hs = hi
        Ps = ttnn.slice(P, (0, 0, 0, 0), (1, 1, 32, 4 * NG), memory_config=_L1)
        out = self._conv(hs, Ps, side, conv)
        ttnn.deallocate(Ps)
        if hs is not hi:
            ttnn.deallocate(hs)
        if hi is not h:
            ttnn.deallocate(hi)
        r = ttnn.to_memory_config(out, e.resid_mem)
        ttnn.deallocate(out)
        return r

    def draft_graph(self):
        """The block in self.x_emb (rows 0..7 at positions self.pos[8]) -> (final-normed hidden, top-16 values / ids)."""
        e = self.eng
        x = self.x_emb
        cs = self._cos_sin(B)
        for i, L in enumerate(self.layers):
            n = e._norm(x, L["in_norm"])
            ac = L["attention_conv"]
            Pa = ac["proj"](n, out_mem=_L1)  # [1,1,32,1536]: side / tap / group columns, the padding never read
            h = self._conv_any(n, Pa, 0, ac)
            ttnn.deallocate(n)
            y = self._lin(h, L["qkv"], (NH + 2 * NKV) * HD)
            ttnn.deallocate(h)
            q = self._heads(y, 0, NH * HD, NH, B)
            k = self._heads(y, NH * HD, (NH + NKV) * HD, NKV, B)
            v = self._heads(y, (NH + NKV) * HD, (NH + 2 * NKV) * HD, NKV, B)
            ttnn.deallocate(y)
            q = self._rot(ttnn.rms_norm(q, weight=L["q_norm"], epsilon=1e-6, memory_config=_L1), cs)
            k = self._rot(ttnn.rms_norm(k, weight=L["k_norm"], epsilon=1e-6, memory_config=_L1), cs)
            self._write_kv(i, k, v, B)
            ttnn.deallocate(k)
            ttnn.deallocate(v)
            qd = ttnn.to_memory_config(q, DRAM)
            ttnn.deallocate(q)
            o = self.gqa(qd, self.kp[i], self.vp[i], self.pos[B], e.pager.pt1)  # [1,1,32,4096], rows >= 8 zero
            ttnn.deallocate(qd)
            a = L["o"](o, out_mem=_L1)
            out = self._conv_any(a, Pa, 1, ac)
            ttnn.deallocate(a)
            ttnn.deallocate(Pa)
            x2 = ttnn.add(x, out, memory_config=e.resid_mem)
            ttnn.deallocate(out)
            if x is not self.x_emb:
                ttnn.deallocate(x)
            x = x2
            n = e._norm(x, L["post_norm"])
            mc = L["mlp_conv"]
            Pm = mc["proj"](n, out_mem=_L1)
            h = self._conv_any(n, Pm, 0, mc)
            ttnn.deallocate(n)
            gt = L["gate"](h, out_mem=None)
            up = L["up"](h, out_mem=None)
            ttnn.deallocate(h)
            m = self.swiglu(gt, up)  # in the down projection's input layout
            ttnn.deallocate(gt)
            ttnn.deallocate(up)
            d = L["down"](m, out_mem=_L1)
            ttnn.deallocate(m)
            out = self._conv_any(d, Pm, 1, mc)
            ttnn.deallocate(d)
            ttnn.deallocate(Pm)
            x2 = ttnn.add(x, out, memory_config=e.resid_mem)
            ttnn.deallocate(out)
            ttnn.deallocate(x)
            x = x2
        for t in cs:
            ttnn.deallocate(t)
        hn = e._norm(x, self.final_norm)
        ttnn.deallocate(x)
        hp = self._lin(hn, self.hproj, NR)  # selector's hidden projection [32, 256]
        outs = e._lm_head_rows(hn, self.lm_chunks)
        ttnn.deallocate(hn)
        # top-k per vocabulary chunk (no concat of the logits); two reads for the host: [hp | values per chunk] (bf16)
        # and [ids per chunk] (uint16), the chunks' candidates merged in _unpack
        vs, ids = [], []
        for o in outs:
            v, i = ttnn.topk(o, TOPK, dim=-1, largest=True, sorted=True, memory_config=DRAM)
            ttnn.deallocate(o)
            vs.append(v)
            ids.append(i)
        pv = ttnn.concat([hp] + vs, dim=-1, memory_config=DRAM)
        pi = ttnn.concat(ids, dim=-1, memory_config=DRAM) if len(ids) > 1 else ids[0]
        for t in [hp] + vs + (ids if len(ids) > 1 else []):
            ttnn.deallocate(t)
        return [pv, pi]

    def _unpack(self, outs):
        """Draft outputs -> hp [7, 256], (values, ids) [7, TOPK] of rows 1..7 (ids in the head's vocabulary), sorted."""
        pv = ttnn.to_torch(outs[0]).reshape(32, -1)[1:B].float()
        pi = ttnn.to_torch(outs[1]).reshape(32, -1)[1:B].long()
        hp, C = pv[:, :NR], len(self.lm_chunks)
        if C == 1:
            return hp, pv[:, NR:NR + TOPK], pi[:, :TOPK]
        off = torch.tensor([lo for lo, _, _ in self.lm_chunks]).repeat_interleave(TOPK)
        v, j = torch.topk(pv[:, NR:NR + C * TOPK], TOPK, dim=-1)
        return hp, v, torch.gather(pi[:, :C * TOPK] + off, 1, j)

    def capture(self):
        """Trace the context commits of the decode modes (8 rows: DFlash2 / n-gram steps; 4 rows: MTP steps in the
        hybrid mode, the decode-size prefill chunks) and the draft; the 32-row commits (prefill) stay eager."""
        for T in (4, B):
            tid = ttnn.begin_trace_capture(self.dev, cq_id=0)
            self.commit_graph(T)
            ttnn.end_trace_capture(self.dev, tid, cq_id=0)
            self.traces[("commit", T)] = tid
        tid = ttnn.begin_trace_capture(self.dev, cq_id=0)
        outs = self.draft_graph()
        ttnn.end_trace_capture(self.dev, tid, cq_id=0)
        self.traces["draft"] = (tid, outs)

    # ---------------- host API ----------------
    def commit(self, pos, T):
        """Append the context K/V of positions pos .. pos+T-1 from the target features of the last forward_spec."""
        self._rope(pos, T)
        tr = self.traces.get(("commit", T))
        if tr is not None:
            ttnn.execute_trace(self.dev, tr, cq_id=0, blocking=False)
        else:
            self.commit_graph(T)

    def draft(self, anchor, pos):
        """7 proposals after the anchor token at position pos (context committed up to pos - 1)."""
        e = self.eng
        x = torch.zeros(1, 1, 32, H, dtype=torch.bfloat16)
        x[0, 0, :B] = e.embed_rows([anchor] + [MASK] * (B - 1))
        ttnn.copy_host_to_device_tensor(
            ttnn.from_torch(x, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, memory_config=e.resid_mem), self.x_emb)
        e.pager.ensure(pos + B)
        self._rope(pos, B)
        tr = self.traces.get("draft")
        if tr is not None:
            ttnn.execute_trace(self.dev, tr[0], cq_id=0, blocking=False)
            outs, own = tr[1], False
        else:
            outs, own = self.draft_graph(), True
        hp, unary, cand = self._unpack(outs)
        if own:
            for t in outs:
                ttnn.deallocate(t)
        if self.vocab_map is not None:
            cand = self.vocab_map[cand]
        return self.select(hp, unary, cand, anchor)

    def select(self, hp, unary, cand, anchor):
        """Greedy walk of the candidate selector: score[s, prev, cur] = unary + <pred[prev] * hp_s, succ[cur]>, hp the
        hidden projection of row s (device). Only the row of the chosen predecessor is scored at each step."""
        succ = self.succ[cand].float()  # [7, K, 256]
        out, prev = [], anchor
        for s in range(B - 1):
            sc = unary[s] + succ[s] @ (self.pred[prev].float() * hp[s])
            prev = int(cand[s, int(sc.argmax())])
            out.append(prev)
        return out

    def select_full(self, hp, unary, cand, anchor):
        """Reference form of select (all predecessor rows scored), for tests."""
        prev_ids = torch.cat([torch.full((1, TOPK), anchor), cand[:-1]])
        pred = self.pred[prev_ids].float()
        succ = self.succ[cand].float()
        scores = unary[:, None, :] + torch.einsum("spr,scr->spc", pred * hp[:, None], succ)
        out, prev = [], 0
        for s in range(B - 1):
            j = int(scores[s, prev].argmax())
            out.append(int(cand[s, j]))
            prev = j
        return out
