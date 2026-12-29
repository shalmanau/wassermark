"""Known-material diagnostic. No external API or neural model."""
from __future__ import annotations

from collections import Counter
import argparse
from pathlib import Path

from wassermark.wordcode import words
from .engine import LIMIT, PROFILES, Q, R, ranks, suffix, trial
from .complete import expected_tests, observed, spectrum
from .run import HERE, inputs, read, save
from .patches import cut, sentences, versions
from .transfer import old_pairs, train, transfer, filtered, Rules


KEYS = (2063,2069,2081)


def donors(held_out, docs):
    yield from old_pairs()
    for i,text,seq,patches in docs:
        if i == held_out:
            continue
        for s,edits in zip(seq,patches,strict=True):
            for p in edits:
                for q in p.forms:
                    yield cut(s,p), q


def available(text, rules):
    """Extract on a new text with no suggestions for that text."""
    seq = sentences(text)
    edits = [transfer(s,rules) for s in seq]
    rows,dropped = filtered(seq,edits)
    return rows,dropped,edits


def from_grid(seq, edits, arm):
    if arm=="B0":
        return [versions(s,p) for s,p in zip(seq,edits,strict=True)], {}, edits
    rows,dropped = filtered(seq,edits)
    return rows,dropped,edits


def analyze(i,arm,n,rows,dropped,edits):
    ways = suffix(rows,n//4)
    total = sum(ways[0])
    count = total if arm in ("B0","C") else min(total,LIMIT)
    values = ranks(rows,ways,count)
    v = values[:LIMIT]
    all_data = {"formal":total,"examined":len(v),"sentences":[len(row) for row in rows],
                "methods":dict(Counter(p.kind for pp in edits for p in pp)),
                "discarded":dropped,"observed":[observed(v,seed) for seed in KEYS]}
    spec = spectrum(v)
    for k in PROFILES:
        all_data[k] = {"shifts":spec["shifts"][k],"trials":[
            trial(rows,ways,v,seed,k,arm=="C" or (arm=="T" and seed==KEYS[0]))
            for seed in KEYS]}
    all_data["rare_shifts"] = spec["shifts"]["wide_other"]
    if arm=="C":
        tests = expected_tests(v,Q["one"])
        assert tests["shifts"] == spec["shifts"]["one"]
        all_data["early"] = tests
    if arm in ("B0","C"):
        all_data["complete"] = dict(**spectrum(values),observed=[observed(values,seed) for seed in KEYS])
    return {"id":i,"arm":arm,"words":n,"all":all_data}


def run(interim=None):
    docs = list(inputs())
    out = []
    for arm in ("C","T","T0","B0"):
        for i,text,seq,patches in docs:
            if arm in ("T","T0"):
                rules = train(donors(i,docs)) if arm=="T" else Rules({},{})
                data = available(text,rules)
            else:
                data = from_grid(seq,patches,arm)
            item = analyze(i,arm,len(words(text)),*data)
            out.append(item)
            print(i,arm,"ok",flush=True)
        if arm=="T" and interim is not None:
            save(interim,out)
    save(HERE/"c_results.json",out)


if __name__=="__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--interim",type=Path)
    run(cli.parse_args().interim)
