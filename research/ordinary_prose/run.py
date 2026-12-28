"""R4, one sample per question and arm. Cache answers outside the repository."""
import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from wassermark.prose_generate import ProseWriter, answer, load_model, vocabulary
from wassermark.wordcode import words

HERE = Path(__file__).parent
KEYS = (3643, 3671, 3691)
MODES = ("plain", "presence", "8", "16")


def questions(model):
    a = json.loads((HERE.parent/"gfusion/questions.json").read_bytes())
    b = json.loads((HERE/"questions.json").read_bytes())
    return [(en if model == "fast" else ru["prompt"], ru["criterion"])
            for ru, en in zip(a["questions"], b, strict=True)]


def options(i, arm):
    key = np.random.default_rng([8, KEYS[i%3]]).bytes(32)
    value = int(np.random.default_rng([364271, i]).integers(65536))
    width = int(arm) if arm.isdecimal() else 0
    return key, dict(bits=width, value=value % (1 << width) if width else None,
                     plain=arm == "plain")


def run(directory, out, model, threads=2):
    out.mkdir(exist_ok=True, parents=True)
    vocab = vocabulary(directory/"Qwen3-0.6B/tokenizer.json")
    tic = perf_counter()
    engine = load_model(directory, model, threads=threads)
    init = perf_counter() - tic
    print(model, "init", round(init, 2), flush=True)
    for i, (q, _) in enumerate(questions(model)):
        for mode in np.random.default_rng(364270+i).permutation(MODES):
            path = out/f"{model}-{i}-{mode}.json"
            if path.exists():
                raise FileExistsError(path)
            key, opts = options(i, mode)
            writer = ProseWriter(vocab, key, **opts)
            row = dict(model=model, question=i, arm=str(mode), seed=364272+i,
                       key=KEYS[i%3], bits=opts["bits"], value=opts["value"], init=init)
            try:
                text, meta = answer(engine, model, writer, [{"role":"user","content":q}],
                                    seed=364272+i)
            except (RuntimeError, ValueError) as ex:
                text, meta = "", {"failed":str(ex)}
            row.update(text=text, meta=meta, n=len(words(text)),
                       sha256=hashlib.sha256(text.encode()).hexdigest())
            path.write_text(json.dumps(row, ensure_ascii=False))
            print(model, i, mode, row['n'], round(meta.get('seconds', 0), 2), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("model", choices=["ar", "ar4", "fast"])
    p.add_argument("--threads", type=int, default=2)
    run(**vars(p.parse_args()))
