"""DFlash2 drafter on the device (eager) vs the torch reference: replays saved sequences (scripts/dflash_capture.py)
through the engine 1..4 rows at a time, committing the drafter context exactly up to each anchor, drafts 7 tokens
there and counts the accepted prefix (greedy), like scripts/dflash_accept.py. Also compares the first drafts with the
CPU reference.  python scripts/test_dflash.py FEATS.pt [n_seqs=2]"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))  # repo root, for `import tsugumi`
import os
import sys
import time

import torch
import ttnn

from tsugumi.dflash import B, DFlashDrafter
from tsugumi.model import Precision, Qwen35Engine
from tsugumi.paths import CACHE, MODEL


def main():
    data = torch.load(sys.argv[1])
    n_seqs = int(sys.argv[2]) if len(sys.argv) > 2 else 2
    dev = ttnn.open_device(device_id=0, trace_region_size=256 << 20, l1_small_size=24576)
    try:
        eng = Qwen35Engine(dev, MODEL, Precision("bfp4"), f"{CACHE}/bfp4", max_seq=8192, log=lambda m: None)
        eng.init_spec(4, mtp=True)
        t0 = time.time()
        dr = DFlashDrafter(eng, os.path.expanduser("~/models/Qwen3.8-27B-DFlash2"), log=lambda m: None)
        eng.dflash = dr
        print(f"drafter ready in {time.time() - t0:.0f}s", flush=True)
        eng.use_T(4)
        tot_steps = tot_toks = 0
        for k, s in enumerate(data["seqs"][:n_seqs]):
            full, P = s["prompt"] + s["output"], len(s["prompt"])
            eng.pager.release(eng.pager.blocks)
            eng.reset_spec()
            done, a_prev = 0, 0

            def advance(to):  # run the target over [done, to) in chunks of <= 4 rows, committing the drafter context
                nonlocal done, a_prev
                while done < to:
                    chunk = full[done:min(done + 4, to)]
                    eng.set_inputs_spec(chunk, done, a_prev)
                    eng.forward_spec()
                    eng._last_snap_all = True
                    dr.commit(done, 4)
                    a_prev = len(chunk)
                    done += len(chunk)

            advance(P)
            p, steps, toks, first = P, 0, 0, None
            t1 = time.time()
            while p < len(full) - 1:
                d = dr.draft(full[p], p)
                if first is None:
                    first = d
                n = 0
                while n < B - 1 and p + 1 + n < len(full) and d[n] == full[p + 1 + n]:
                    n += 1
                steps += 1
                toks += n + 1
                advance(p + n + 1)
                p += n + 1
            tot_steps += steps
            tot_toks += toks
            print(f"seq {k}: device DFlash2 {toks / steps:.2f} tok/step ({steps} steps, {time.time() - t1:.0f}s); "
                  f"first drafts {first} vs output {full[P + 1:P + B]}", flush=True)
        print(f"all: {tot_toks / tot_steps:.2f} tok/step")
    finally:
        ttnn.close_device(dev)


if __name__ == "__main__":
    main()
