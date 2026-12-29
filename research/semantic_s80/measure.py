"""Re-score the frozen S61 and S74 edits without a search over cutoffs."""
from __future__ import annotations

import argparse
from functools import lru_cache
import gc
import json
from math import log, log1p
from pathlib import Path
from statistics import median
from time import process_time

import numpy as np

from research.counterfactual_s61.pilot import distance
from research.prose_model.trees import ATOM
from research.phrase_s65.patches import sentences
from wassermark.minilm import MiniLM
from wassermark.wordcode import words
from .fetch import PRIMARY
from .nli import MODELS, NLI

HERE = Path(__file__).parent


def read(name):
    return json.loads((HERE.parent / (name + ".json")).read_text())


def dataset():
    s = read("counterfactual_s61/candidates")["records"]
    marks = read("counterfactual_s61/reviews")
    assert set(marks) == {"1", "2"} and set(marks["1"]["marks"]) == set(marks["2"]["marks"])
    for key in sorted(marks["1"]["marks"]):
        i, j = map(int, key.split("-"))
        src, alt = s[i]["source"], s[i]["proposals"][j]["text"]
        grades = [r["marks"][key]["grade"] for r in marks.values()]
        yield "S61", key, src, alt, grades
    sentences74 = {d["id"]: sentences(d["text"]) for d in read("inline_s70/source")}
    catalog = read("inline_s74/catalog")
    ratings = read("inline_s74/grades")
    assert len({r["index"] for r in ratings}) == len(ratings) == sum(r["review"] for r in catalog)
    for row in ratings:
        i = row["index"]
        item = catalog[i]
        src = sentences74[item["doc"]][item["sentence"]].strip()
        match = list(ATOM.finditer(src))[item["position"]]
        assert item["review"] and match.group() == item["original"]
        for j, (option, grade) in enumerate(zip(item["choices"], row["scores"], strict=True)):
            alt = src[:match.start()] + option["word"] + src[match.end():]
            yield "S74", f"{i}-{j}", src, alt, [grade]


def auc(labels, scores):
    pos = [s for lab, s in zip(labels, scores, strict=True) if lab]
    neg = [s for lab, s in zip(labels, scores, strict=True) if not lab]
    return sum(int(p > n) + .5 * int(p == n) for p in pos for n in neg) / (len(pos) * len(neg))


def odds(p):
    p = max(1e-12, min(p, 1-1e-12))
    return log(p) - log1p(-p)


def relative(pair, self_src, self_alt):
    a = pair["forward"]["entailment"]
    b = pair["backward"]["entailment"]
    h = 2*a*b / (a + b) if a + b > 0 else 0
    d = min(odds(a)-odds(self_src), odds(b)-odds(self_alt))
    c = pair["contradiction"]
    valid = min(a, b) >= .9 and (c is None or c <= .03)
    return dict(M=min(a, b), H=h, D=d, keep=valid, strict=valid and d >= -log(2),
                self_src=self_src, self_alt=self_alt, contradiction=c)


def compute(models, encoder, keys, data, out):
    cpu = {}
    t = process_time()
    model = MiniLM(encoder)
    encode = lru_cache(maxsize=None)(model.encode)
    details = []
    for group, key, src, alt, grades in data:
        orig, changed = words(src), words(alt)
        cos = float(encode(src) @ encode(alt))
        details.append(dict(group=group, key=key, sem=all(g[0] == "1" for g in grades),
                            ok=all(g == "111" for g in grades), cos=cos,
                            edit=-distance(orig, changed) / max(len(orig), len(changed))))
    cpu["cos"] = process_time() - t
    del encode, model
    gc.collect()
    for name in keys:
        model = NLI(models, name)
        cache = {}
        t = process_time()
        for i, (row, (_, _, src, alt, _)) in enumerate(zip(details, data, strict=True), 1):
            for a in (src, alt):
                if a not in cache:
                    cache[a] = model(a, a)["entailment"]
            row[name] = relative(model(src, alt), cache[src], cache[alt])
            if i % 50 == 0:
                print(name, i, round(process_time() - t, 3), flush=True)
        cpu[name] = {"pairs": len(cache) + len(data), "seconds": process_time() - t}
        del cache, model
        gc.collect()
    out.mkdir(parents=True, exist_ok=True)
    evidence = dict(cpu=cpu, rows=details, names=keys)
    (out / "evidence.json").write_text(json.dumps(evidence, indent=2, allow_nan=False) + "\n")
    return evidence


def summarize(evidence):
    output = {}
    for group in ("S61", "S74"):
        subset = [r for r in evidence["rows"] if r["group"] == group]
        sem, ok = ([r[k] for r in subset] for k in ("sem", "ok"))
        scores = {k: [r[k] for r in subset] for k in ("edit", "cos")}
        filters = {}
        for name in evidence["names"]:
            entries = [r[name] for r in subset]
            for k in ("M", "H", "D"):
                scores[name + "_" + k] = [e[k] for e in entries]
            for k in ("keep", "strict"):
                mask = [i for i, item in enumerate(entries) if item[k]]
                passed = sum(ok[i] for i in mask)
                filters[name + "_" + k] = dict(
                    accepted=len(mask), valid=passed, meaning=sum(sem[i] for i in mask),
                    eligible=passed * 2 >= sum(ok) and passed * 20 >= len(mask) * 19)
            filters[name + "_self"] = median(e["self_src"] for e in entries)
        output[group] = dict(n=len(subset), meaning=sum(sem), strict=sum(ok),
                             sem_auc={key: auc(sem, s) for key, s in scores.items()},
                             ok_auc={key: auc(ok, s) for key, s in scores.items()}, filters=filters)
    return output


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("models", type=Path)
    cli.add_argument("encoder", type=Path)
    cli.add_argument("out", type=Path)
    cli.add_argument("--models-to-save", nargs="+", choices=MODELS, default=list(PRIMARY))
    args = cli.parse_args()
    material = list(dataset())
    print("pairs", len(material), flush=True)
    evidence = compute(args.models, args.encoder, args.models_to_save, material, args.out)
    result = summarize(evidence)
    (args.out / "summary.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(evidence["cpu"])
