"""S12 repeated HC3 control. Reuse the uniform word-symbol table across A and B."""
import argparse
from collections import Counter
from functools import reduce
import json
from operator import xor
from pathlib import Path

from scipy.stats import binomtest

from wassermark.sentence_payload import segments
from wassermark.wordcode import MIN_WORDS
from research.sentence_sync.negative import load
from .common import SEEDS, key, reader


PROFILES = [(m,a) for m in ("A","B") for a in (.001,.01)]


def run(folder, out, *, rate=False):
    info = json.loads((Path(__file__).parents[1]/"sentence_payload/data.json").read_bytes())
    full = load(folder/"neg-full.jsonl", info["full_sha256"])
    groups, n = info["groups"], info["n"]
    assert len(full) == n
    profiles = [("Ar",.001),("Br",.001)] if rate else PROFILES
    if rate:
        from .rate_capacity import system
        codecs = {(mode,a,s):system(mode,key(s)) for s in SEEDS for mode,a in profiles}
    else:
        codecs = {(mode,a,s):reader(mode,key(s),a) for s in SEEDS for mode,a in profiles}
    stats = {k:{name:Counter() for name in groups} for k in codecs}
    for i, original in enumerate(full):
        for name in groups:
            text = original[name]
            blocks = segments(text)
            m = len(blocks)
            enough = sum(map(len,blocks)) >= MIN_WORDS
            for seed in SEEDS:
                model = codecs[profiles[0][0], .001, seed]
                seq = tuple(reduce(xor,map(model._color,b),0) for b in blocks)
                for mode, a in profiles:
                    k = mode, a, seed
                    r, c = codecs[k], stats[k][name]
                    if enough and r.rank_limit(m+int(r.sync)) >= r.widths[0]:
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
    result = dict(sha256=info["full_sha256"], n=n, tests=tests, groups=groups, profiles={})
    for mode, a in profiles:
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
    p.add_argument("--rate", action="store_true",help="instead evaluate the 24 S12r comparisons")
    run(**vars(p.parse_args()))
