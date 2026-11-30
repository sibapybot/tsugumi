"""MTP / DFlash2 switching study. Step 1 (device): generate with TSUGUMI_DFLASH_SHADOW=1 (every step drafts with both
drafters) and time each part of a step; step 2 (host): score both proposals of every step against the output and
compare switching rules offline (each rule walks the recorded steps in order and pays the measured part costs).
  python scripts/analyze_dflash_switch.py collect OUT.pt [max_new=512]
  python scripts/analyze_dflash_switch.py sim OUT.pt"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))  # repo root, for `import tsugumi`
import collections
import os
import sys
import time

import torch

PROMPTS_EXTRA = [  # mixed content: prose around code, lists, tables
    "Pythonのデコレータとは何か、例を3つ挙げて日本語で説明してください。",
    "Write a README section that explains how to install and run a small Flask app, with commands.",
    "SQLのJOINの種類を表にまとめ、それぞれの使い所を説明してください。",
    "Compare REST and GraphQL in a markdown table, then give a short recommendation.",
]


def collect(out_path, max_new):
    os.environ["TSUGUMI_DFLASH_SHADOW"] = "1"
    os.environ.setdefault("TSUGUMI_NGRAM", "0")
    import ttnn
    from transformers import AutoTokenizer

    from scripts.bench_mtp_depth import PROMPTS
    from tsugumi.dflash import DFlashDrafter
    from tsugumi.generator import Generator
    from tsugumi.model import Precision, Qwen35Engine
    from tsugumi.paths import CACHE, MODEL
    tok = AutoTokenizer.from_pretrained(MODEL)
    dev = ttnn.open_device(device_id=0, trace_region_size=512 << 20, l1_small_size=24576)
    cost = collections.defaultdict(list)
    try:
        eng = Qwen35Engine(dev, MODEL, Precision("bfp4"), f"{CACHE}/bfp4", max_seq=8192, log=lambda m: None)
        eng.init_spec(4, mtp=True, verify_T=8)
        eng.init_prefill(32)
        eng.init_verify(8)
        eng.dflash = DFlashDrafter(eng, os.path.expanduser("~/models/Qwen3.8-27B-DFlash2"), log=lambda m: None)
        eng.capture_all()
        gen = Generator(eng)
        dfl = eng.dflash

        def timed(obj, name, key):
            f = getattr(obj, name)

            def g(*a, **k):
                ttnn.synchronize_device(dev)
                t0 = time.perf_counter()
                r = f(*a, **k)
                ttnn.synchronize_device(dev)
                kk = key(*a, **k)
                if kk is not None:
                    cost[kk].append(time.perf_counter() - t0)
                return r
            setattr(obj, name, g)
        timed(eng, "run_spec", lambda toks, *a, **k: f"verify{eng.key}")
        timed(eng.mtp, "run", lambda toks, *a, **k: "mtp_run")
        timed(dfl, "commit", lambda pos, T: f"commit{T}")
        timed(dfl, "draft", lambda *a: "draft")
        res = []
        for p in PROMPTS + PROMPTS_EXTRA:
            ids = tok.apply_chat_template([{"role": "user", "content": p}], add_generation_prompt=True,
                                          enable_thinking=False)
            ids = list(ids if isinstance(ids, list) else ids["input_ids"])
            gen.reset()
            st = {}
            out = list(gen.generate(ids, max_new=max_new, stats=st))
            res.append(dict(prompt=p, ids=ids, out=out, shadow=st.get("shadow", [])))
            print(f"{len(out)} tokens, {len(res[-1]['shadow'])} steps recorded: {p[:40]!r}", flush=True)
        c = {k: sum(v) / len(v) * 1e3 for k, v in cost.items()}
        print("part costs (ms): " + ", ".join(f"{k} {v:.2f}" for k, v in sorted(c.items())), flush=True)
        torch.save(dict(seqs=res, cost=c), out_path)
    finally:
        ttnn.close_device(dev)


def accepted(d, full, p):
    n = 0
    while d is not None and n < len(d) and p + 1 + n < len(full) and d[n] == full[p + 1 + n]:
        n += 1
    return n


def sim(path):
    data = torch.load(path)
    c = data["cost"]
    # step costs (ms). MTP step: 4-row verify + fill + 2 chained MTP runs; DFlash2 step: 8-row verify + draft.
    # The context upkeep of the other drafter: DFlash2 commit (4 rows) on MTP steps, MTP fill on DFlash2 steps
    m_step = c["verify4"] + 3 * c["mtp_run"]
    d_step = c["verify8"] + c["draft"] + c["commit8"]
    upkeep_m, upkeep_d = c["commit4"], c["mtp_run"]
    print(f"step costs: MTP {m_step:.1f} ms (+{upkeep_m:.1f} DFlash2 commit), DFlash2 {d_step:.1f} ms "
          f"(+{upkeep_d:.1f} MTP fill)")
    seqs = []
    for s in data["seqs"]:
        full = s["ids"] + s["out"]
        rows = []
        for p, kind, md, dd in s["shadow"]:
            if md is None or dd is None:
                continue  # n-gram / forced steps
            rows.append((accepted(md, full, p), accepted(dd, full, p), p))
        seqs.append((s["prompt"], rows, full, len(s["ids"])))

    def run(policy, upkeep=True):
        """policy(state, rows, i) -> 'm' / 'd'. Returns tok/s per prompt and overall."""
        per, T, N = [], 0.0, 0
        for prompt, rows, full, P in seqs:
            st = dict(mode="d", ema=1.7, m_steps=0, m_full=0)
            t = n_tok = 0
            for i, (nm, nd, p) in enumerate(rows):
                ch = policy(st, rows, i, full, p, P)
                if ch == "m":
                    t += m_step + (upkeep_m if upkeep else 0)
                    n_tok += 1 + nm
                else:
                    t += d_step + (upkeep_d if upkeep == "fill" else 0)
                    n_tok += 1 + nd
                st["last"] = (ch, nm if ch == "m" else nd)
            per.append(n_tok / t * 1e3)
            T += t
            N += n_tok
        return per, N / T * 1e3

    def ema_policy(low=0.7, w=0.3, probe=16, probe_ema=0.25):
        def pol(st, rows, i, full, p, P):
            if "last" in st:
                ch, n = st["last"]
                if ch == "d":
                    st["ema"] = (1 - w) * st["ema"] + w * n
                    if st["ema"] < low:
                        st.update(mode="m", m_steps=0, m_full=0)
                else:
                    st["m_steps"] += 1
                    st["m_full"] = st["m_full"] + 1 if n == 3 else 0
                    if st["m_full"] >= 2 or st["m_steps"] >= probe:
                        st.update(mode="d", ema=low + probe_ema)
            return st["mode"]
        return pol

    def oracle(st, rows, i, full, p, P):
        nm, nd, _ = rows[i]
        return "m" if (1 + nm) / m_step >= (1 + nd) / d_step else "d"

    def in_code(st, rows, i, full, p, P):  # inside a ``` block of the answer so far
        return "d" if sum(t == FENCE for t in full[P:p + 1]) % 2 else "m"

    from transformers import AutoTokenizer
    from tsugumi.paths import MODEL
    tok = AutoTokenizer.from_pretrained(MODEL)
    fence_ids = {i for t, i in tok.get_vocab().items() if "```" in tok.convert_tokens_to_string([t])}
    global FENCE

    class _F:
        def __eq__(self, t):
            return t in fence_ids
    FENCE = _F()
    rules = [("MTP only", lambda *a: "m", False), ("DFlash2 only", lambda *a: "d", False),
             ("auto (current: EMA 0.3, low 0.7, probe 16)", ema_policy(), True)]
    for low in (0.5, 1.0, 1.3):
        for pr in (8, 32, 64):
            rules.append((f"auto low {low} probe {pr}", ema_policy(low=low, probe=pr), True))
    rules += [("inside ``` -> DFlash2, else MTP", in_code, True),
              ("oracle per step (both known)", oracle, True)]
    names = [s[0][:14] for s in seqs]
    print(f"{'rule':48s} {'all':>6s}  " + " ".join(f"{n[:7]:>7s}" for n in names))
    for name, pol, up in rules:
        per, allr = run(pol, up)
        print(f"{name:48s} {allr:6.1f}  " + " ".join(f"{v:7.1f}" for v in per))
    # per prompt: mean accepted of each drafter and how often each wins
    print("\nper prompt: steps, mean accepted MTP / DFlash2, share of steps where DFlash2 gives more tokens/ms")
    for prompt, rows, _, _ in seqs:
        if not rows:
            continue
        nm = sum(r[0] for r in rows) / len(rows)
        nd = sum(r[1] for r in rows) / len(rows)
        win = sum((1 + r[1]) / d_step > (1 + r[0]) / m_step for r in rows) / len(rows)
        print(f"  {len(rows):4d}  {nm:.2f} / {nd:.2f}  {100 * win:3.0f}%  {prompt[:50]!r}")
    # predictability: does the last step's winner predict this step's winner?
    same = tot = 0
    for _, rows, _, _ in seqs:
        w = [(1 + r[1]) / d_step > (1 + r[0]) / m_step for r in rows]
        same += sum(a == b for a, b in zip(w, w[1:]))
        tot += max(len(w) - 1, 0)
    print(f"\nthe winner of a step repeats at the next step in {100 * same / tot:.0f}% of the steps")


if __name__ == "__main__":
    if sys.argv[1] == "collect":
        collect(sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 512)
    else:
        sim(sys.argv[2])
