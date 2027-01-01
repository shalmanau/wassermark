"""Conservative estimate of potential evidence in editor preference for constructions."""

from collections import Counter
import argparse
import json
from pathlib import Path
from statistics import median, mean
from math import log2, exp, log
from random import Random

from research.holdout198.cache import documents, fetch
from wassermark.meaning_native import safe_bank, prepare
from wassermark.meaning_text import _pieces, apply
from wassermark.meaning_transport import send_fixed


def grams(t):
    p = _pieces(t)
    a = p.tokens
    for m in (1, 2, 3):
        for i in range(len(a) - m + 1):
            if p.groups[i] == p.groups[i + m - 1]:
                yield " ".join("#" if u.isdecimal() else u for u in a[i : i + m])


def sample(doc, bank, k, did):
    rng = Random(int(did) + 208000)
    choices = list(bank)
    rng.shuffle(choices)
    selected = []
    for e in choices:
        if all(v.start > e.end + 1 or e.start > v.end + 1 for v in selected):
            selected.append(e)
            if len(selected) == k:
                break
    return apply(doc, sorted(selected, key=lambda x: x.start))


def features(t):
    return Counter(grams(t))


def score(data, coef):
    return sum(coef.get(k, 0) * min(n, 2) for k, n in data.items())


def metrics(xs, ys, ref):
    assert xs and ys
    comparisons = sum((b > a) + 0.5 * (b == a) for a in xs for b in ys) / (
        len(xs) * len(ys)
    )
    gains = []
    for tau in (0.25, 0.5, 1, 1.5, 2):
        baseline = log2(mean(exp(tau * v) for v in ref))
        ans = [tau * v / log(2) - baseline for v in ys]
        gains.append(round(median(ans), 2))
    return dict(pos=len(ys), neg=len(xs), auc=round(comparisons, 4), bits=gains)


def run(folder, probe, output):
    before = Counter()
    after = Counter()
    cases = []
    for i, did, n, t in documents(folder / "more.jsonl", 0, 640, [1000]):
        edits, _ = fetch(folder / "cache" / "1000" / (did + ".json"), t)
        bank = safe_bank(t, prepare(t, edits))
        original = features(t)
        if i < 400:
            before.update(original)
            for k in range(3):
                after.update(features(sample(t, bank, 16, int(did) + 10000000 * k)))
            if i % 50 == 0:
                print(i, flush=True)
        else:
            sim = features(sample(t, bank, 16, did))
            packet = None
            if i >= 520:
                v = Random(154000 + int(did)).getrandbits(32)
                packet = send_fixed(t, v, 32, bank, mode="N")
            cases.append((original, sim, features(packet.text) if packet else None))
            if i % 10 == 0:
                print(i, flush=True)
    actual = []
    for i, did, n, t in documents(probe / "test.jsonl", 0, 80, [1000]):
        path = probe / "study" / (did + "-new.txt")
        if path.exists():
            actual.append((features(t), features(path.read_text())))
    out = {}
    for smoothing in (1, 3, 10):
        for support in (4, 8, 16):
            coef = {
                k: log((v / 3 + smoothing) / (before[k] + smoothing))
                for k, v in after.items()
                if abs(v / 3 - before[k]) >= support
                and abs(v / 3 - before[k]) >= 0.1 * before[k]
            }

            def vals(items, j):
                return [score(pair[j], coef) for pair in items if pair[j] is not None]

            ref = vals(cases[:120], 0)
            x = vals(cases[120:], 0)
            key = "%d-%d" % (smoothing, support)
            entry = dict(
                weights=len(coef),
                sim=metrics(x, vals(cases[120:], 1), ref),
                test=metrics(x, vals(cases[120:], 2), ref),
                s198=metrics(vals(actual, 0), vals(actual, 1), ref),
            )
            out[key] = entry
            print(key, entry, flush=True)
    output.write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for arg in ("folder", "probe", "output"):
        p.add_argument(arg, type=Path)
    run(**vars(p.parse_args()))
