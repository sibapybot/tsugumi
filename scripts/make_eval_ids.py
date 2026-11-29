"""python scripts/make_eval_ids.py DATA_DIR  (DATA_DIR/wikitext: Salesforce/wikitext wikitext-2-raw-v1, DATA_DIR/wiki40b-ja: range3/wiki40b-ja)
Token chunks for the quality experiments (bfp4 / bfp8 / GPTQ).
eval_ids.pt: ja (wiki40b-ja test), en (wikitext-2 test), code (transformers' Python sources), N x C each.
calib_ids.pt: separate text (wiki40b-ja validation, wikitext-2 train, torch's Python sources) for GPTQ."""
import glob, os, random, re, sys
import pyarrow.parquet as pq
import torch
from transformers import AutoTokenizer

D = sys.argv[1] if len(sys.argv) > 1 else os.path.dirname(os.path.abspath(__file__))  # data dir (downloads below)
MODEL = os.environ["TSUGUMI_MODEL_DIR"]
tok = AutoTokenizer.from_pretrained(MODEL)
SP = sys.prefix + "/lib/python3.10/site-packages"


def wiki40b(path, n_chars):
    out, n = [], 0
    for t in pq.read_table(path).column("text").to_pylist():
        t = re.sub(r"_START_ARTICLE_\n|_START_SECTION_\n|_START_PARAGRAPH_\n", "\n", t).replace("_NEWLINE_", "\n")
        out.append(t.strip())
        n += len(t)
        if n > n_chars:
            break
    return "\n\n".join(out)


def wikitext(path):
    return "".join(pq.read_table(path).column("text").to_pylist())


def code(pkg, n_chars, seed):
    files = sorted(glob.glob(f"{SP}/{pkg}/**/*.py", recursive=True))
    random.Random(seed).shuffle(files)
    out, n = [], 0
    for f in files:
        s = open(f, errors="ignore").read()
        if len(s) < 2000:
            continue
        out.append(s)
        n += len(s)
        if n > n_chars:
            break
    return "\n\n".join(out)


def chunks(text, N, C):
    ids = tok.encode(text)
    assert len(ids) >= N * C, (len(ids), N * C)
    return torch.tensor(ids[:N * C]).view(N, C)


N, C = 8, 1024
ev = dict(ja=chunks(wiki40b(f"{D}/wiki40b-ja/test.parquet", 60000), N, C),
          en=chunks(wikitext(f"{D}/wikitext/wikitext-2-raw-v1/test-00000-of-00001.parquet"), N, C),
          code=chunks(code("transformers", 120000, 0), N, C))
torch.save(ev, f"{D}/eval_ids.pt")
NC = 16
cal = dict(ja=chunks(wiki40b(f"{D}/wiki40b-ja/validation.parquet", 120000), NC, C),
           en=chunks(wikitext(f"{D}/wikitext/wikitext-2-raw-v1/train-00000-of-00001.parquet"), NC, C),
           code=chunks(code("torch", 240000, 1), NC, C))
torch.save(cal, f"{D}/calib_ids.pt")
print({k: tuple(v.shape) for k, v in ev.items()}, {k: tuple(v.shape) for k, v in cal.items()})
