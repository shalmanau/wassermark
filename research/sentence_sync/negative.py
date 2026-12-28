"""Fixed-key corpus check. Reuse the pinned lexical cache across S9b profiles."""
import argparse
from collections import Counter
from functools import reduce
import hashlib
import json
from operator import xor
from pathlib import Path

from scipy.stats import binomtest

from wassermark.sentence_payload import segments, WIDTHS
from wassermark.wordcode import MIN_WORDS
from .pilot import SEEDS, key
from .reader import Sync


def load(path, digest):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"source digest mismatch: {path.name}")
    return [json.loads(row) for row in data.splitlines()]


def run(folder, out):
    info = json.loads((Path(__file__).parents[1]/"sentence_payload/data.json").read_bytes())
    short = load(folder/"neg.jsonl", info["data_sha256"])
    full = load(folder/"neg-full.jsonl", info["full_sha256"])
    groups, n = info["groups"], info["n"]
    assert len(full) == len(short) == n
    codecs = {(mode,a,s):Sync(key(s),alpha=a,protection=mode)
              for s in SEEDS for mode,a in WIDTHS}
    stats = {k:{name:Counter() for name in groups} for k in codecs}
    assert all(not any(r.hypotheses(1)) for r in codecs.values())
    for i, (plain, original) in enumerate(zip(short,full,strict=True)):
        assert plain["id"] == original["id"]
        for name in groups:
            assert len(segments(plain[name])) == 1
            text = original[name]
            blocks = segments(text)
            m = len(blocks)
            enough = sum(map(len,blocks)) >= MIN_WORDS
            for seed in SEEDS:
                model = codecs["one", .001, seed].base
                seq = tuple(reduce(xor,map(model._color,b),0) for b in blocks)
                for mode, a in WIDTHS:
                    k = mode, a, seed
                    r, c = codecs[k], stats[k][name]
                    if enough and any(r.hypotheses(m)):
                        c["eligible"] += 1
                        h = r.read(seq)
                        if h.detected:
                            c["hits"] += 1
                            c[f"bits_{h.bits}"] += 1
                        if h.reason == "ambiguous":
                            c["ambiguous"] += 1
                        if i % 251 == 0:
                            assert h == r.decode(text)
                    elif i % 251 == 0:
                        assert not r.decode(text).detected
        if (i+1) % 1000 == 0:
            print("processed",i+1,flush=True)
    tests = len(codecs)*len(groups)
    result = dict(sha256=info["full_sha256"], n=n, old_one_segment=n*len(groups),
                  old_hits=0, tests=tests, groups=groups, profiles={})
    for mode, a in WIDTHS:
        entry = dict(eligible=0, hits=0, n=n*len(groups)*len(SEEDS), seeds={})
        for seed in SEEDS:
            group = entry["seeds"][seed] = {}
            for name in groups:
                c = stats[mode,a,seed][name]
                k, b = c["hits"], c["eligible"]
                test = binomtest(k, b, a, alternative="greater")
                entry["eligible"] += b
                entry["hits"] += k
                group[name] = dict(n=n, eligible=b, hits=k, rate=k/n, conditional=k/b,
                                   interval=list(binomtest(k,n).proportion_ci()),
                                   interval_eligible=list(binomtest(k,b).proportion_ci()),
                                   p_above_alpha=test.pvalue,
                                   adjusted=min(1.,test.pvalue*tests), counts=c)
        entry["rate"] = entry["hits"]/entry["n"]
        entry["conditional"] = entry["hits"]/entry["eligible"]
        p = min(x["adjusted"] for group in entry["seeds"].values() for x in group.values())
        entry["min_adjusted"] = p
        entry["passed"] = entry["rate"] <= a and p >= .05
        result["profiles"][f"{mode}-{a}"] = entry
        print(mode, a, entry["hits"], entry["eligible"], p, entry["passed"], flush=True)
    out.write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("out", type=Path)
    run(**vars(p.parse_args()))
