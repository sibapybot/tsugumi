"""MTP draft depth: tokens per step, decode speed and per-position acceptance for chains of 3..7 MTP drafts
(depth > 3 verified in the 8-row mode). Greedy; the outputs must not depend on the depth.
  python scripts/bench_mtp_depth.py [depths=3,4,5,6,7] [max_new=256] [n_prompts=8]
n-gram drafts are off (TSUGUMI_NGRAM=0 is set here) so only the MTP chain is measured."""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))  # repo root, for `import tsugumi`
import os
import sys
import time

os.environ["TSUGUMI_NGRAM"] = "0"
import ttnn
from transformers import AutoTokenizer

from tsugumi.generator import Generator
from tsugumi.model import Precision, Qwen35Engine
from tsugumi.paths import CACHE, MODEL

PROMPTS = [
    "Pythonでクイックソートを実装して、計算量も説明してください。",
    "Write a short story about a lighthouse keeper who finds a message in a bottle.",
    "日本の四季について、それぞれの特徴を説明してください。",
    "Explain how a transformer neural network works, step by step.",
    "C言語で連結リストを反転する関数を書いてください。",
    "What are the main differences between TCP and UDP?",
    "富士山について小学生向けに説明してください。",
    "Write a haiku sequence about autumn rain, then explain each one.",
]


def main():
    depths = [x if x == "auto" else int(x) for x in (sys.argv[1] if len(sys.argv) > 1 else "3,4,5,6,7").split(",")]
    max_new = int(sys.argv[2]) if len(sys.argv) > 2 else 256
    n_prompts = int(sys.argv[3]) if len(sys.argv) > 3 else 8
    tok = AutoTokenizer.from_pretrained(MODEL)
    dev = ttnn.open_device(device_id=0, trace_region_size=512 << 20, l1_small_size=24576)
    try:
        eng = Qwen35Engine(dev, MODEL, Precision("bfp4"), f"{CACHE}/bfp4", max_seq=8192, log=lambda m: None)
        eng.init_spec(4, mtp=True, verify_T=8)
        eng.init_prefill(32)
        eng.init_verify(8)
        if os.environ.get("TSUGUMI_DFLASH") == "1":
            from tsugumi.dflash import DFlashDrafter
            eng.dflash = DFlashDrafter(eng, os.path.expanduser("~/models/Qwen3.8-27B-DFlash2"), log=lambda m: None)
        eng.capture_all()
        gen = Generator(eng)
        prompts = []
        for p in PROMPTS[:n_prompts]:
            ids = tok.apply_chat_template([{"role": "user", "content": p}], add_generation_prompt=True,
                                          enable_thinking=False)
            prompts.append(list(ids if isinstance(ids, list) else ids["input_ids"]))
        ref = None
        print(f"{'depth':>5} {'tok/step':>8} {'decode tok/s':>12} {'ms/step':>8}  accepted drafts per step "
              f"(share of steps: 0, 1, 2, ...)   same output as depth {depths[0]}", flush=True)
        for depth in depths:
            gen.mtp_depth_auto = depth == "auto"
            gen.mtp_depth = gen.k if depth == "auto" else depth
            outs, steps, toks, t_dec, hist, dsum = [], 0, 0, 0.0, [0] * 16, 0
            per_prompt, df_share = [], []
            for ids in prompts:
                gen.reset()
                st = {}
                t0 = time.perf_counter()
                first = None
                out = []
                for t in gen.generate(ids, max_new=max_new, stats=st):
                    if first is None:
                        first = time.perf_counter()
                    out.append(t)
                dt = time.perf_counter() - first
                outs.append(out)
                steps += st["steps"]
                toks += len(out) - 1  # tokens after the first (the first comes from the prefill)
                t_dec += dt
                for i, v in enumerate(st.get("mtp_hist", [])):
                    hist[i] += v
                dsum += st.get("mtp_depth_sum", 0)
                per_prompt.append((len(out) - 1) / dt)
                if "dflash_next" in st or "mtp_next" in st:  # TSUGUMI_DFLASH_MODE=auto: share of DFlash2 steps
                    df_share.append(st.get("dflash_next", 0) / max(st.get("dflash_next", 0) + st.get("mtp_next", 0), 1))
            if ref is None:
                ref = outs
                if os.environ.get("BENCH_OUT"):
                    import json
                    json.dump(outs, open(os.environ["BENCH_OUT"], "w"))
            same = sum(a == b for a, b in zip(outs, ref))
            n = sum(hist)
            share = ", ".join(f"{100 * h / n:.0f}" for h in hist[:(gen.mtp_depth_max if depth == "auto" else depth) + 1])
            print(f"{str(depth):>5} {toks / steps:8.2f} {toks / t_dec:12.1f} {t_dec / steps * 1e3:8.1f}  [{share}] %   "
                  f"{same}/{len(outs)}   mean drafts {dsum / max(n, 1):.2f}", flush=True)
            print("      per prompt tok/s: " + " ".join(f"{v:.1f}" for v in per_prompt), flush=True)
            if df_share:
                print("      DFlash2 share of steps %: " + " ".join(f"{100 * v:.0f}" for v in df_share), flush=True)
    finally:
        ttnn.close_device(dev)


if __name__ == "__main__":
    main()
