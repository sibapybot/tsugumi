"""Format-aware GPTQ for the TT block formats (CPU), written as weight overrides the engine converts as usual.

  python scripts/gptq_bfp.py CALIB_IDS.pt OUT_DIR [--prec bfp4] [--set group[@layers]=dtype ...]
                             [--groups mlp_gu,mlp_down,...] [--tokens 24576] [--damp 0.01] [--layers N]
  then: TSUGUMI_WEIGHT_OVERRIDES=OUT_DIR (one L<i>.safetensors per layer; a rerun skips the layers saved) with a cache dir that has no converted copy of those matrices
  (scripts/gptq_cache.py makes one from the bfp4 cache with links for everything else).

The TT block formats (bfp4_b / bfp8_b) share one exponent per 16 values that are contiguous along the last dim of the
ttnn weight [K = in, N = out]: 16 output channels at one input index (scripts/quantstudy.py emulates the host packer
exactly, scripts verified bit-equal and idempotent). GPTQ quantizes one input index (a column of the torch weight
[out, in]) at a time, all output channels at once, so the format's quantizer is applied as is: per column, groups of
16 consecutive output rows, round to nearest even with the shared max exponent; the error is spread over the columns
not quantized yet with the inverse Hessian of the layer input (H = X^T X over the calibration tokens). Columns go in
order of decreasing diag(H) (act order; the grouping is along the outputs, so any column order is valid). The engine's
fused matrices (gdn in = qkv | z | a | b, attention q | k | v | gate) concatenate whole blocks of 16 rows, so the groups
are the same as in these per-module weights. The values written are exactly representable, so the engine's
round-to-nearest conversion reproduces them (requantizing is the identity).

Layers run one at a time like scripts/ref_ppl.py (bf16 checkpoint in fp32): the calibration hidden states go through
the layer with the original weights while the input Hessians accumulate, every matrix is quantized to its engine
format (GPTQ for the groups in --groups, else round to nearest, the engine's conversion), and the states go through
the quantized layer again as the next layer's input (sequential GPTQ: later layers see the quantization of earlier
ones)."""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))  # repo root, for `import tsugumi`
import argparse
import os
import time

import torch
from safetensors.torch import save_file

import tsugumi.paths as tsugumi_paths
from scripts.quantstudy import bfp_quant
from tsugumi.model import LM_PREFIX, LazySD, Precision

MANT = {"bfp4": 3, "bfp8": 7}
# HF module -> (engine precision group, input key: modules with the same key share their input / Hessian)
MODULES = {
    "linear_attn.in_proj_qkv": ("gdn_in", "gdn_in"), "linear_attn.in_proj_z": ("gdn_in", "gdn_in"),
    "linear_attn.in_proj_a": ("gdn_in", "gdn_in"), "linear_attn.in_proj_b": ("gdn_in", "gdn_in"),
    "linear_attn.out_proj": ("gdn_out", "gdn_out"),
    "self_attn.q_proj": ("attn_qkvg", "attn_in"), "self_attn.k_proj": ("attn_qkvg", "attn_in"),
    "self_attn.v_proj": ("attn_qkvg", "attn_in"), "self_attn.o_proj": ("attn_o", "attn_o"),
    "mlp.gate_proj": ("mlp_gu", "mlp_in"), "mlp.up_proj": ("mlp_gu", "mlp_in"), "mlp.down_proj": ("mlp_down", "mlp_down"),
}


def quant_rows(w, mant):
    """w [out, k] (columns of the torch weight): each column quantized in groups of 16 consecutive output rows."""
    return bfp_quant(w.t().contiguous(), mant).t()


def gptq(W, H, mant, damp=0.01, block=128):
    """W [out, in] fp32, H [in, in] (sum of x x^T). Returns the quantized W (values on the format's grid)."""
    W = W.clone().float()
    dead = torch.diag(H) == 0
    perm = torch.argsort(torch.diag(H), descending=True)
    W = W[:, perm]
    W[:, dead[perm]] = 0
    H = H[perm][:, perm]  # a copy (fp32: the down projection's 17408^2 Hessian is 1.2 GB)
    d = H.diagonal()  # a view: edits H
    d[dead[perm]] = 1
    d += damp * torch.mean(d)
    for dt in (torch.float32, torch.float64):  # fp64 only if the fp32 factorization fails
        try:
            L = torch.linalg.cholesky(H if dt == torch.float32 else H.to(dt))
            break
        except torch.linalg.LinAlgError:
            if dt == torch.float64:
                raise
    del H  # one K x K buffer at a time (the down projection's are 1.2 GB)
    L = torch.cholesky_inverse(L)
    Hinv = torch.linalg.cholesky(L, upper=True).float()
    del L
    K = W.shape[1]
    Q = torch.zeros_like(W)
    for i1 in range(0, K, block):
        i2 = min(i1 + block, K)
        W1 = W[:, i1:i2].clone()
        Q1, E1 = torch.zeros_like(W1), torch.zeros_like(W1)
        Hi = Hinv[i1:i2, i1:i2]
        for i in range(i2 - i1):
            w = W1[:, i]
            q = quant_rows(w[:, None], mant)[:, 0]
            Q1[:, i] = q
            e = (w - q) / Hi[i, i]
            W1[:, i:] -= e[:, None] * Hi[i, i:][None]
            E1[:, i] = e
        Q[:, i1:i2] = Q1
        W[:, i2:] -= E1 @ Hinv[i1:i2, i2:]
    return Q[:, torch.argsort(perm)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ids")
    ap.add_argument("out", help="directory: one L<i>.safetensors per layer")
    ap.add_argument("--prec", default="bfp4")
    ap.add_argument("--set", nargs="*", default=[], help="engine precision overrides (as eval_ppl.py)")
    ap.add_argument("--groups", default="mlp_gu,mlp_down,gdn_in,gdn_out,attn_qkvg,attn_o",
                    help="precision groups quantized with GPTQ (their bfp4 / bfp8 format); the rest round to nearest")
    ap.add_argument("--tokens", type=int, default=24576, help="calibration tokens (from the start of each set)")
    ap.add_argument("--damp", type=float, default=0.01)
    ap.add_argument("--sub", type=int, default=2, help="chunks per layer call")
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--layers", type=int, default=0, help="debug: only the first N layers")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    from transformers import AutoConfig
    from transformers.initialization import no_init_weights
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5DecoderLayer, Qwen3_5TextRotaryEmbedding

    prec = Precision(a.prec, **dict(kv.split("=") for kv in a.set))
    groups = set(a.groups.split(",")) if a.groups else set()
    cfg = AutoConfig.from_pretrained(tsugumi_paths.MODEL).text_config
    cfg._attn_implementation = "sdpa"
    sd = LazySD(tsugumi_paths.MODEL)
    data = torch.load(a.ids)
    ids = torch.cat([v for v in data.values()], 0)  # [N, C]
    C = ids.shape[1]
    per = a.tokens // C // len(data)
    ids = torch.cat([v[:per] for v in data.values()], 0)
    N = ids.shape[0]
    print(f"calibration: {N} chunks x {C} tokens ({', '.join(data)}); GPTQ groups {sorted(groups)}", flush=True)
    emb = sd[LM_PREFIX + "embed_tokens.weight"]
    h = emb[ids].float()
    del emb
    rot = Qwen3_5TextRotaryEmbedding(config=cfg)
    pos = torch.arange(C)[None].expand(a.sub, C)
    os.makedirs(a.out, exist_ok=True)
    t_start = time.time()

    def run(layer, hs, keep=True):
        """The layer over the states hs, in place (keep=False: outputs dropped, for the Hessian pass)."""
        for b in range(0, N, a.sub):
            x = hs[b:b + a.sub]
            pp = pos[: x.shape[0]]
            pe = rot(x, pp[None].expand(3, -1, -1))
            y = layer(x, position_embeddings=pe, attention_mask=None, position_ids=pp, past_key_values=None)
            if keep:
                hs[b:b + a.sub] = y
            del y

    with torch.no_grad():
        for i in range(a.layers or cfg.num_hidden_layers):
            t0 = time.time()
            lp = prec.layer(i)
            out = {}
            done = os.path.join(a.out, f"L{i}.safetensors")
            with no_init_weights():
                layer = Qwen3_5DecoderLayer(cfg, i)
            p = f"{LM_PREFIX}layers.{i}."
            layer.load_state_dict({k: sd[p + k].float() for k in layer.state_dict()}, assign=True, strict=True)
            layer.eval()
            mods = {n: m for n, m in layer.named_modules() if n in MODULES}
            if os.path.exists(done):  # resume: this layer's weights from the earlier run, then only the forward
                from safetensors import safe_open
                f = safe_open(done, "pt")
                for n, m in mods.items():
                    k = p + n + ".weight"
                    if k in f.keys():
                        m.weight.data = f.get_tensor(k).float()
                    elif lp.d[MODULES[n][0]] in MANT:
                        m.weight.data = quant_rows(m.weight.data.to(torch.bfloat16).float(), MANT[lp.d[MODULES[n][0]]])
                run(layer, h)
                del layer
                print(f"layer {i}: saved earlier, {time.time() - t0:.0f}s", flush=True)
                continue
            Hs, hooks = {}, []
            for n, m in mods.items():
                g, key = MODULES[n]
                if g not in groups or lp.d[g] not in MANT or key in [k for k, _ in hooks]:
                    continue  # not quantized with GPTQ, or shares the input of a module already hooked

                def hook(mod, inp, key=key):
                    x = inp[0].reshape(-1, inp[0].shape[-1]).float()
                    Hs[key] = Hs.get(key, 0) + x.t() @ x
                hooks.append((key, m.register_forward_pre_hook(hook)))
            run(layer, h, keep=False)  # original weights: input Hessians
            for _, hk in hooks:
                hk.remove()
            t1 = time.time()
            err = []
            last = {MODULES[n][1]: n for n in mods}  # the last module of each input: its Hessian is freed after it
            for n, m in mods.items():
                g, key = MODULES[n]
                fmt = lp.d[g]
                W = m.weight.data
                if g in groups and key in Hs:
                    Q = gptq(W, Hs[key], MANT[fmt], damp=a.damp)
                    out[p + n + ".weight"] = Q.to(torch.bfloat16).contiguous()
                    kind = "gptq"
                else:
                    Q = quant_rows(W.to(torch.bfloat16).float(), MANT[fmt]) if fmt in MANT else W
                    kind = "rtn"
                # output error on the calibration inputs, relative: tr(dW H dW^T) / tr(W H W^T)
                if key in Hs:
                    Hk = Hs[key]
                    dW = Q - W
                    r = (torch.einsum("ok,kl,ol->", dW, Hk, dW) / torch.einsum("ok,kl,ol->", W, Hk, W)).item()
                    rtn = quant_rows(W.to(torch.bfloat16).float(), MANT[fmt]) - W
                    r0 = (torch.einsum("ok,kl,ol->", rtn, Hk, rtn) / torch.einsum("ok,kl,ol->", W, Hk, W)).item()
                    err.append(f"{n.split('.')[-1]} {fmt} {kind} {r0:.2e}->{r:.2e}")
                m.weight.data = Q.float()
                del Q
                if last[key] == n and key in Hs:
                    del Hs[key]
            del Hs
            run(layer, h)  # quantized layer: the next layer's input
            del layer
            print(f"layer {i} ({cfg.layer_types[i]}): hessians {t1 - t0:.0f}s, quant+run {time.time() - t1:.0f}s, "
                  f"total {time.time() - t_start:.0f}s | rel. output err (rtn->gptq) " + ", ".join(err), flush=True)
            save_file(out, done)
    print(f"saved to {a.out}", flush=True)


if __name__ == "__main__":
    main()
