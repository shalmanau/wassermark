"""Cross-check Qwen projections on four archived S49 answers, no model weights."""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
from pathlib import Path

import numpy as np

from research.trace_s49.audit import check_text, tokenizer, verify_rows, MODELS
from research.trace_s49.blind import read
from wassermark.lexical_pivot import Lexicon
from wassermark.pivot_sampling import Projection
from wassermark.prose_generate import vocabulary
from wassermark.wordcode import words
from .adapter import Reader, Writer, load_common
from .edits import relabel

HERE = Path(__file__).parent
S49 = HERE.parent/"trace_s49"


def signatures(tok, path):
    raw = tok.to_str().encode()
    spec = json.loads(raw)
    extras = spec.pop("added_tokens")
    # Extra names must not override any ordinary lexical ID.
    if min(row["id"] for row in extras) < 151643:
        raise ValueError("unexpected ordinary ID override")
    b = json.dumps(spec,sort_keys=True,ensure_ascii=False,separators=(",",":")).encode()
    return dict(raw=hashlib.sha256(path.read_bytes()).hexdigest(),
                serialized=hashlib.sha256(raw).hexdigest(),
                extras=len(extras),ordinary=hashlib.sha256(b).hexdigest())


def check(models):
    model_path = models/"Qwen3-0.6B"/"tokenizer.json"
    baseline = vocabulary(model_path)
    lex = Lexicon(baseline)
    old = Projection(baseline)
    seed = 680914
    key = np.random.default_rng([8,seed]).bytes(32)
    info = {"base":signatures(baseline,model_path)}
    jobs = {row["id"]:row for row in read(S49/"questions.jsonl")}
    for family, stem in (("ar4","answers"),("ar","ar"),("fast","fast")):
        tok = tokenizer(models,family)
        details = signatures(tok,models/MODELS[family]/"tokenizer.json")
        if details["ordinary"] != info["base"]["ordinary"]:
            raise ValueError("different tokenizer model or normalizer")
        stage = "ar4" if family == "ar4" else "paired"
        root = S49/"evidence"/stage
        source = read(root/(stem+".jsonl"))
        checks = {}
        for lang in (("ru","en") if family=="ar4" else ("en",)):
            question = lang+"-01-existing"
            item, = (r for r in source if r["id"]==question)
            check_text(tok,item,jobs[question])
            common = load_common(lang)
            writer = Writer(tok,key,seed,common)
            reader = Reader(lex,key,common)
            with np.load(root/item["file"],allow_pickle=False) as data:
                history = verify_rows(data,item)
            steps = off = changed = 0
            active = set()
            for s in history:
                if not s.ready:
                    off += 1
                    continue
                steps += 1
                visible = words(baseline.decode(s.prefix,skip_special_tokens=False))
                coarse = old.project(s.prefix,s.options)[2]
                expected = relabel(coarse,visible,"split",common)
                actual = writer.labels(s.prefix,s.options)
                if expected != actual:
                    raise ValueError("model and canonical labels differ")
                changed += sum(a!=b for a,b in zip(actual,coarse,strict=True))
                active.update(e for e in actual if e is not None)
            checks[question] = dict(ready=steps,unready=off,compared=steps*64,changed=changed,
                                    distinct=len(active),units=reader.certify(item["text"]).units)
            del writer
            gc.collect()
        info[family] = dict(details,checks=checks)
        del tok
        gc.collect()
    return info


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("models",type=Path)
    arg = cli.parse_args()
    report = check(arg.models)
    (HERE/"tokenizers.json").write_text(json.dumps(report,indent=2,sort_keys=True)+"\n")
    print("verified", [row.get("checks") for row in report.values()])
