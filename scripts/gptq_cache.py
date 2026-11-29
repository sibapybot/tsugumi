"""Cache dir for weight overrides (scripts/gptq_bfp.py): links to every converted tensor of a base cache except the
matrices built from overridden weights, which the engine then converts from TSUGUMI_WEIGHT_OVERRIDES.

  python scripts/gptq_cache.py OVERRIDES(.safetensors or dir) BASE_CACHE_DIR NEW_CACHE_DIR
e.g. base $TSUGUMI_CACHE_DIR/bfp4 -> new $TSUGUMI_CACHE_DIR/bfp4-gptq; run with --cache bfp4-gptq (eval_ppl.py) or
TSUGUMI_CACHE_DIR / the server's cache option pointing at its parent."""
import os
import re
import sys

from safetensors import safe_open

# HF module of an overridden weight -> engine cache file prefix (the fused matrices it is part of)
PREFIX = [(r"layers\.(\d+)\.mlp\.gate_proj", "L{}.mlp.gate"), (r"layers\.(\d+)\.mlp\.up_proj", "L{}.mlp.up"),
          (r"layers\.(\d+)\.mlp\.down_proj", "L{}.mlp.down"),  # also down_kp (the prefill's packed copy)
          (r"layers\.(\d+)\.linear_attn\.in_proj_", "L{}.gdn.in"), (r"layers\.(\d+)\.linear_attn\.out_proj", "L{}.gdn.out"),
          (r"layers\.(\d+)\.self_attn\.[qkv]_proj", "L{}.attn.qkvg"), (r"layers\.(\d+)\.self_attn\.o_proj", "L{}.attn.o")]


def main():
    ov, base, new = sys.argv[1:4]
    drop = set()
    files = sorted(os.path.join(ov, x) for x in os.listdir(ov) if x.endswith(".safetensors")) if os.path.isdir(ov) else [ov]
    for k in (k for fn in files for k in safe_open(fn, "pt").keys()):
        for pat, pre in PREFIX:
            m = re.search(pat, k)
            if m:
                drop.add(pre.format(m.group(1)))
                break
        else:
            raise SystemExit(f"no cache mapping for {k}")
    os.makedirs(new, exist_ok=True)
    linked = skipped = 0
    for f in sorted(os.listdir(base)):
        dst = os.path.join(new, f)
        if any(f.startswith(p + ".") or f.startswith(p + "_") for p in drop):
            if os.path.islink(dst):
                os.unlink(dst)
            skipped += 1
            continue
        if not os.path.lexists(dst):
            os.symlink(os.path.abspath(os.path.join(base, f)), dst)
        linked += 1
    print(f"{new}: {linked} links, {skipped} files left to convert from the overrides ({len(drop)} matrices)")


if __name__ == "__main__":
    main()
