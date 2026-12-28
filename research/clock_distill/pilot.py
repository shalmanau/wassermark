"""Frozen-trajectory screen for a blind reader distilled on separate prompts."""
from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import numpy as np

from research.clock_distill.reader import NAMES, Features, Profile, read
from research.clock_race.frozen import versions
from research.diffusion.align import digest
from research.pivot_choice.features import tokenizer
from research.prose_race.availability import documents, verify
from research.prose_race.context_fast import frozen_visible
from wassermark.clock_race import ClockRace, ClockSampler

VIEWS = ("clean", "forced", "reverse", "wrong")
FAMILIES = ("long", "ar", "fast")


def decoded(doc, p, field_seed, classes):
    field, coins, edit = [np.random.default_rng(s) for s in field_seed.spawn(3)]
    key, wrong = field.bytes(32), field.bytes(32)
    sampler = ClockSampler(ClockRace(classes, key), coins)
    out = [None] * len(p)
    for pos in np.argsort(doc.steps, kind="stable"):
        out[pos] = sampler.draw(p[pos], doc.ids[pos])
    text = classes.tok.decode(out, skip_special_tokens=False)
    clean, _, reverse, _, forced, _ = versions(classes.tok, text, edit)
    return ((clean, key), (forced, key), (reverse, key), (clean, wrong))


def summarize(x, cpu):
    if not np.isfinite(x).all() or x.max() > 1+1e-14 or x.min() < 0:
        raise ArithmeticError("invalid p-values")
    n, reps, _, _ = x.shape
    levels = {}
    signs = np.array(list(itertools.product((-1, 1), repeat=n)))
    for alpha in (.01, .001):
        rec = {}
        for j, view in enumerate(VIEWS):
            a = (x[:, :, j] <= alpha).astype(int)
            counts = {k: int(v) for k,v in zip(NAMES, a.sum(axis=(0, 1)), strict=True)}
            by_source = {k: v.tolist() for k,v in zip(NAMES, a.sum(axis=1).T, strict=True)}
            paired = {}
            for i, method in enumerate(NAMES[1:], 1):
                diff = a[:, :, 0] - a[:, :, i]
                means = diff.mean(axis=1)
                # Exact sign randomization is descriptive, not a population test on a random corpus.
                sums = diff.sum(axis=1)
                sign = (np.abs(signs @ sums) >= abs(sums.sum())).mean()
                paired[method] = {"gain": float(means.mean()), "wins": int((diff > 0).sum()),
                                  "losses": int((diff < 0).sum()), "positive": int((means > 0).sum()),
                                  "negative": int((means < 0).sum()),
                                  "se_sources": float(means.std(ddof=1)/np.sqrt(n)),
                                  "sign_randomization": float(sign)}
            rec[view] = {"hits": counts, "by_source": by_source, "paired": paired}
        levels[str(alpha)] = rec
    return {"sources": n, "repeats": reps, "trials": n*reps, "levels": levels,
            "full_median_cpu_ms": float(np.median(cpu)), "full_p95_cpu_ms": float(np.quantile(cpu,.95))}


def evaluate(family, docs, features, profile):
    n = 192 if family == "long" else 64
    values = np.empty((len(docs), n, len(VIEWS), len(NAMES)))
    cpu = np.empty_like(values[..., 0])
    for i, doc in enumerate(docs):
        p = doc.distribution(.9, 64)
        for rep in range(n):
            key = np.random.SeedSequence([73723, FAMILIES.index(family), i, rep])
            for j, (s, k) in enumerate(decoded(doc, p, key, features.classes)):
                values[i, rep, j], cpu[i, rep, j] = read(s, k, features, profile)
        print(family, i+1, len(docs), flush=True)
    return summarize(values, cpu)


def run(tokenizer_path, trace, extended, opus, profile_path, out):
    features = Features(tokenizer(tokenizer_path), opus)
    profile = Profile.load(profile_path)
    sha = {"trace": verify(trace), "tokenizer": digest(tokenizer_path), "profile": digest(profile_path)}
    reference = json.loads((Path(__file__).parent.parent/"prose_race/fast_raw.json").read_text())
    long = []
    for row in reference["rows"]:
        path = extended / f"{row['index']:02}-raw.npz"
        sha[path.name] = digest(path)
        long.append(frozen_visible(path, row))
    short = {f: documents(trace, f) for f in ("ar", "fast")}
    if [d.source for d in short["ar"]] != [d.source for d in short["fast"]]:
        raise ValueError("unmatched source order")
    groups = {}
    for family in FAMILIES:
        docs = long if family == "long" else short[family][16:]
        groups[family] = evaluate(family, docs, features, profile)
        print(groups[family]["levels"]["0.01"]["forced"]["hits"], flush=True)
    primary = groups["long"]["levels"]
    p = primary["0.01"]["forced"]["paired"]
    gates = {"F":p["F"]["gain"] >= .05,
             "excess": p["excess"]["gain"] >= .02,
             "F_rare": primary["0.001"]["forced"]["paired"]["F"]["gain"] >= 0,
             "global": p["global"]["gain"] >= .01,
             "clean": all(g["levels"]["0.01"]["clean"]["paired"]["F"]["gain"] >= -.02
                          for g in groups.values())}
    print(gates)
    data = {"sha256": sha, "seed": 73723, "groups": groups, "gates": gates}
    out.write_text(json.dumps(data, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("tokenizer_path", "trace", "extended", "opus", "profile_path", "out"):
        parser.add_argument(name, type=Path)
    run(**vars(parser.parse_args()))
