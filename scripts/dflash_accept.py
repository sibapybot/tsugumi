"""DFlash2 acceptance study, step 2 (CPU only): a torch reference of the z-lab Qwen3.8-27B-DFlash2 drafter (block 8)
driven by the target hidden states captured on the device (scripts/dflash_capture.py), simulating greedy speculative
decoding over the engine's own greedy outputs: every step drafts 7 tokens after the anchor and accepts the longest
prefix that equals the target's output.
  python scripts/dflash_accept.py FEATS.pt [DRAFT_DIR=~/models/Qwen3.8-27B-DFlash2]
Definitions follow vLLM's qwen3_dflash(2).py (grouped dynamic conv, candidate selector walk) and the Tenstorrent port
by Lottolabs (context K/V: hidden_norm(fc(features)) -> k/v proj, k norm, RoPE; Qwen3 norms use w, not 1 + w)."""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))  # repo root, for `import tsugumi`
import json
import os
import sys
import time

import torch
import torch.nn.functional as F
from safetensors import safe_open

from tsugumi.model import LM_PREFIX, LazySD
from tsugumi.paths import MODEL

H, NH, NKV, HD, B = 5120, 32, 8, 128, 8
GS, TAPS, TOPK, MASK = 16, 2, 16, 248070
NG = H // GS


def mm(x, w):
    """x @ w.T with bf16 weights and inputs (fp32 accumulation), like the bf16 reference serving stacks."""
    return (x.bfloat16() @ w.T).float()


def rms(x, w, eps=1e-6):
    x32 = x.float()
    return x32 * torch.rsqrt(x32.pow(2).mean(-1, keepdim=True) + eps) * w.float()


class Rope:
    def __init__(self, theta=1e7):
        self.inv = 1.0 / (theta ** (torch.arange(0, HD, 2, dtype=torch.float32) / HD))

    def __call__(self, x, pos):  # x [n, heads, HD], pos [n]
        a = pos.float()[:, None] * self.inv[None]
        a = torch.cat([a, a], -1)
        cos, sin = a.cos()[:, None], a.sin()[:, None]
        rot = torch.cat([-x[..., HD // 2:], x[..., :HD // 2]], -1)
        return x * cos + rot * sin


class Drafter:
    def __init__(self, path, embed, lm_head):
        f = safe_open(os.path.join(path, "model.safetensors"), "pt")
        g = lambda k: f.get_tensor(k)  # bf16 (host RAM: the drafter and the target's embedding / lm_head)
        self.fc, self.hidden_norm, self.norm = g("fc.weight"), g("hidden_norm.weight"), g("norm.weight")
        self.layers = []
        for i in range(5):
            p = f"layers.{i}."
            self.layers.append({k: g(p + k) for k in (
                "input_layernorm.weight", "post_attention_layernorm.weight", "self_attn.q_norm.weight",
                "self_attn.k_norm.weight", "self_attn.q_proj.weight", "self_attn.k_proj.weight",
                "self_attn.v_proj.weight", "self_attn.o_proj.weight", "mlp.gate_proj.weight", "mlp.up_proj.weight",
                "mlp.down_proj.weight", "attention_conv.base_kernel", "attention_conv.kernel_projection.weight",
                "mlp_conv.base_kernel", "mlp_conv.kernel_projection.weight")})
        self.pred = f.get_tensor("candidate_selector.predecessor_codebook")  # bf16 [V, 256]
        self.succ = f.get_tensor("candidate_selector.successor_codebook")
        self.hproj = g("candidate_selector.hidden_projection.weight")
        self.embed, self.lm_head = embed, lm_head  # target's (bf16)
        self.vocab = None  # optional LongTensor of allowed draft ids (TSUGUMI_DFLASH_VOCAB=draft: the MTP draft vocabulary)
        self.rope = Rope()
        self.K = [torch.zeros(0, NKV, HD) for _ in range(5)]
        self.V = [torch.zeros(0, NKV, HD) for _ in range(5)]

    def reset(self):
        self.K = [torch.zeros(0, NKV, HD) for _ in range(5)]
        self.V = [torch.zeros(0, NKV, HD) for _ in range(5)]

    def commit(self, feats, pos):
        """feats [n, 5, H] target hidden states (layers 5..61) of committed positions pos [n]."""
        c = rms(mm(feats.reshape(len(pos), -1), self.fc), self.hidden_norm)
        for i, L in enumerate(self.layers):
            k = mm(c, L["self_attn.k_proj.weight"]).view(-1, NKV, HD)
            v = mm(c, L["self_attn.v_proj.weight"]).view(-1, NKV, HD)
            k = self.rope(rms(k, L["self_attn.k_norm.weight"]), pos)
            self.K[i] = torch.cat([self.K[i], k])[-2048:]
            self.V[i] = torch.cat([self.V[i], v])[-2048:]

    @staticmethod
    def conv(x, delta, base):
        """grouped dynamic conv over the block rows (vLLM _grouped_conv); x [B, H], delta [B, TAPS, NG]."""
        blocks = x.view(B, NG, GS)
        coef = base.view(1, TAPS, NG, GS) + delta.unsqueeze(-1)
        out = coef[:, 0] * blocks
        for tap in range(1, TAPS):
            shifted = F.pad(blocks[:-tap], (0, 0, 0, 0, tap, 0))
            out = out + coef[:, tap] * shifted  # row r < tap is zero-padded (position within the block)
        return out.reshape(B, H)

    def draft(self, anchor, p):
        ids = torch.tensor([anchor] + [MASK] * (B - 1))
        pos = torch.arange(p, p + B)
        x = self.embed[ids].float()
        for i, L in enumerate(self.layers):
            res = x
            n = rms(x, L["input_layernorm.weight"])
            co = mm(n, L["attention_conv.kernel_projection.weight"]).view(B, 2, TAPS, NG)
            h = self.conv(n, co[:, 0], L["attention_conv.base_kernel"][0])
            q = self.rope(rms(mm(h, L["self_attn.q_proj.weight"]).view(B, NH, HD), L["self_attn.q_norm.weight"]), pos)
            k = self.rope(rms(mm(h, L["self_attn.k_proj.weight"]).view(B, NKV, HD), L["self_attn.k_norm.weight"]), pos)
            v = mm(h, L["self_attn.v_proj.weight"]).view(B, NKV, HD)
            K = torch.cat([self.K[i], k]).repeat_interleave(NH // NKV, 1)  # [ctx + B, NH, HD]
            V = torch.cat([self.V[i], v]).repeat_interleave(NH // NKV, 1)
            att = torch.softmax(torch.einsum("qhd,khd->hqk", q, K) * HD**-0.5, -1)  # not causal
            o = torch.einsum("hqk,khd->qhd", att, V).reshape(B, NH * HD)
            o = mm(o, L["self_attn.o_proj.weight"])
            x = res + self.conv(o, co[:, 1], L["attention_conv.base_kernel"][1])
            res = x
            n = rms(x, L["post_attention_layernorm.weight"])
            co = mm(n, L["mlp_conv.kernel_projection.weight"]).view(B, 2, TAPS, NG)
            h = self.conv(n, co[:, 0], L["mlp_conv.base_kernel"][0])
            m = mm(F.silu(mm(h, L["mlp.gate_proj.weight"])) * mm(h, L["mlp.up_proj.weight"]), L["mlp.down_proj.weight"])
            x = res + self.conv(m, co[:, 1], L["mlp_conv.base_kernel"][1])
        hid = rms(x, self.norm)[1:]  # rows after the anchor propose positions p+1 .. p+B-1
        if self.vocab is not None:
            unary, ci = mm(hid, self.lm_head[self.vocab]).float().topk(TOPK, -1)
            cand = self.vocab[ci]
        else:
            logits = mm(hid, self.lm_head)
            unary, cand = logits.float().topk(TOPK, -1)  # [B-1, K]
        hp = mm(hid, self.hproj)  # [B-1, 256]
        prev_ids = torch.cat([torch.full((1, TOPK), anchor), cand[:-1]])
        pred = self.pred[prev_ids].float()  # [B-1, K(prev), 256]
        succ = self.succ[cand].float()  # [B-1, K(cur), 256]
        scores = unary[:, None, :] + torch.einsum("spr,scr->spc", pred * hp[:, None], succ)
        out, prev = [], 0
        for s in range(B - 1):
            j = int(scores[s, prev].argmax())
            out.append(int(cand[s, j]))
            prev = j
        return out, [int(c) for c in cand[:, 0]]  # selector path, plain top-1 per position (for comparison)


def main():
    data = torch.load(sys.argv[1])
    path = os.path.expanduser(sys.argv[2] if len(sys.argv) > 2 else "~/models/Qwen3.8-27B-DFlash2")
    assert tuple(data["layers"]) == (5, 19, 33, 47, 61)
    sd = LazySD(MODEL)
    t0 = time.time()
    dr = Drafter(path, sd[LM_PREFIX + "embed_tokens.weight"].to(torch.bfloat16), sd["lm_head.weight"].to(torch.bfloat16))
    if os.environ.get("TSUGUMI_DFLASH_VOCAB") == "draft":
        dr.vocab = torch.load(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tsugumi",
                                           "draft_vocab.pt")).long()
        dr.lm_head = dr.lm_head  # rows gathered per call
    print(f"drafter loaded in {time.time() - t0:.0f}s; threads {torch.get_num_threads()}; "
          f"vocab {'draft ' + str(len(dr.vocab)) if dr.vocab is not None else 'full'}", flush=True)
    tot = dict(steps=0, toks=0, top1_toks=0, mtp=0.0)
    hist = [0] * B
    for k, s in enumerate(data["seqs"]):
        full, P, feats = s["prompt"] + s["output"], len(s["prompt"]), s["features"]
        dr.reset()
        dr.commit(feats[:P], torch.arange(P))
        p, steps, toks, top1 = P, 0, 0, 0
        t1 = time.time()
        with torch.no_grad():
            while p < len(full) - 1:
                path_, plain = dr.draft(full[p], p)
                n = 0
                while n < B - 1 and p + 1 + n < len(full) and path_[n] == full[p + 1 + n]:
                    n += 1
                m = 0
                while m < B - 1 and p + 1 + m < len(full) and plain[m] == full[p + 1 + m]:
                    m += 1
                hist[n] += 1
                steps += 1
                toks += n + 1
                top1 += m + 1
                dr.commit(feats[p:p + n + 1], torch.arange(p, p + n + 1))
                p += n + 1
        tot["steps"] += steps
        tot["toks"] += toks
        tot["top1_toks"] += top1
        tot["mtp"] += s["mtp3_tok_per_step"]
        print(f"seq {k}: {len(s['output'])} tokens, DFlash2 {toks / steps:.2f} tok/step (selector), "
              f"top-1 only {top1 / steps:.2f}; MTP-3 on device {s['mtp3_tok_per_step']:.2f}  ({time.time() - t1:.0f}s)",
              flush=True)
    n = tot["steps"]
    print(f"\nall: DFlash2 {tot['toks'] / n:.2f} tok/step (selector), top-1 only {tot['top1_toks'] / n:.2f}; "
          f"MTP-3 mean {tot['mtp'] / len(data['seqs']):.2f}")
    print("accepted drafts per step (share %): " + ", ".join(f"{i}: {100 * h / n:.0f}" for i, h in enumerate(hist)))


if __name__ == "__main__":
    main()
