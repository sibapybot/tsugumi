"""DFlash2 acceptance study, step 1 (device): greedy outputs of the engine and the target hidden states the DFlash2
drafter consumes (outputs of layers 5, 19, 33, 47, 61), at every position of prompt + output.
  python scripts/dflash_capture.py OUT.pt [max_new=256] [n_prompts=8]
Step 2 (CPU, no device): scripts/dflash_accept.py OUT.pt simulates greedy speculative decoding with the drafter."""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))  # repo root, for `import tsugumi`
import os
import sys

os.environ.setdefault("TSUGUMI_NGRAM", "0")
import torch
import ttnn
from transformers import AutoTokenizer

from scripts.bench_mtp_depth import PROMPTS
from tsugumi.generator import Generator
from tsugumi.model import Precision, Qwen35Engine
from tsugumi.paths import CACHE, MODEL

LAYERS = (5, 19, 33, 47, 61)


def forward_capture(eng, rows):
    """Engine.forward_spec (eager) that also returns the residual stream after the LAYERS for the first `rows` rows."""
    feats = {}
    x = eng.x_in
    for idx, L in enumerate(eng.layers):
        h = eng._norm(x, L["in_norm"])
        a = eng._to_resid(L["mix"].forward_spec(h, eng.sh))
        ttnn.deallocate(h)
        x2 = ttnn.add(x, a, memory_config=eng.resid_mem)
        ttnn.deallocate(a)
        if x is not eng.x_in:
            ttnn.deallocate(x)
        x = x2
        h = eng._norm(x, L["post_norm"])
        m = eng._to_resid(L["mlp"](h))
        ttnn.deallocate(h)
        x2 = ttnn.add(x, m, memory_config=eng.resid_mem)
        ttnn.deallocate(m)
        ttnn.deallocate(x)
        x = x2
        if idx in LAYERS:
            feats[idx] = ttnn.to_torch(x).reshape(-1, eng.H)[:rows].to(torch.bfloat16)
    h = eng._norm(x, eng.final_norm)
    ttnn.deallocate(x)
    outs = eng._lm_head_rows(h)
    ttnn.deallocate(h)
    logits, tk = eng._logits_topk(outs)
    v, i = eng.topk_to_host(tk, rows)
    ttnn.deallocate(logits)
    for t in tk:
        ttnn.deallocate(t)
    greedy = [eng._greedy(v[r], i[r]) for r in range(rows)]
    return torch.stack([feats[k] for k in LAYERS], 1), greedy  # [rows, 5, H]


def main():
    out_path = sys.argv[1]
    max_new = int(sys.argv[2]) if len(sys.argv) > 2 else 256
    n_prompts = int(sys.argv[3]) if len(sys.argv) > 3 else 8
    tok = AutoTokenizer.from_pretrained(MODEL)
    dev = ttnn.open_device(device_id=0, trace_region_size=512 << 20, l1_small_size=24576)
    try:
        eng = Qwen35Engine(dev, MODEL, Precision("bfp4"), f"{CACHE}/bfp4", max_seq=8192, log=lambda m: None)
        eng.init_spec(4, mtp=True)
        eng.init_prefill(32)
        eng.capture_all()
        gen = Generator(eng)
        seqs = []
        for p in PROMPTS[:n_prompts]:
            ids = tok.apply_chat_template([{"role": "user", "content": p}], add_generation_prompt=True,
                                          enable_thinking=False)
            ids = list(ids if isinstance(ids, list) else ids["input_ids"])
            gen.reset()
            st = {}
            out = list(gen.generate(ids, max_new=max_new, stats=st))
            seqs.append((ids, out, (st["accepted"] + st["steps"]) / st["steps"]))
            print(f"generated {len(out)} tokens, MTP-3 {seqs[-1][2]:.2f} tok/step", flush=True)
        # teacher forcing (eager; no trace replays after this point)
        res = []
        for ids, out, tps in seqs:
            full = ids + out
            gen.reset()
            eng.use_T(4)
            eng.reset_spec()
            F, G = [], []
            pos, a_prev = 0, 0
            while pos < len(full):
                chunk = full[pos:pos + 4]
                eng.set_inputs_spec(chunk, pos, a_prev)
                f, g = forward_capture(eng, len(chunk))
                eng._last_snap_all = True
                F.append(f)
                G += g
                a_prev = len(chunk)
                pos += len(chunk)
            F = torch.cat(F)
            # the greedy prediction of row t must be token t+1 over the generated part
            agree = sum(G[t] == full[t + 1] for t in range(len(ids) - 1, len(full) - 1))
            print(f"captured {len(full)} positions; teacher-forced greedy agrees with the output on "
                  f"{agree}/{len(out)} tokens", flush=True)
            res.append(dict(prompt=ids, output=out, features=F, mtp3_tok_per_step=tps))
        torch.save(dict(layers=LAYERS, seqs=res), out_path)
        print("saved", out_path)
    finally:
        ttnn.close_device(dev)


if __name__ == "__main__":
    main()
