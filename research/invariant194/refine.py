"""Refine contrastive node/edge selection with cross-document evidence."""

from __future__ import annotations

import argparse
import json
from bisect import bisect_left
from collections import Counter, defaultdict
from pathlib import Path

from wassermark.meaning_junction import TYPES
from wassermark.meaning_skeleton import Skeleton
from wassermark.meaning_text import _digest, _pieces, words

from .fit import odd, shape
from .pilot import data, distortions, evaluate, neighbors


def label(w):
    return "#" if w.isdecimal() else w


def edges(a, b):
    x, y = shape(a), shape(b)
    yield "T" + x + y
    yield "R" + label(a)
    yield "L" + label(b)
    yield "P" + y + label(a)
    yield "Q" + x + label(b)
    if len(a) > 4:
        yield "S" + a[-3:]
    if len(b) > 4:
        yield "U" + b[-3:]
    if len(a) > 3 and len(b) > 3:
        if a[-2:] == b[-2:]:
            yield "B"
        if a[-1] == b[-1]:
            yield "A"
        if a[:2] == b[:2]:
            yield "I"


def rules(l, old, r, new):
    a = odd(old) ^ odd(new)
    b = odd(zip((l, *old), (*old, r))) ^ odd(zip((l, *new), (*new, r)))
    return {"W" + label(w) for w in a} | {rule for x, y in b for rule in edges(x, y)}


def bank_rules(p, edits):
    for e in edits:
        a = bisect_left(p.starts, e.start)
        b = bisect_left(p.ends, e.end) + 1
        if not (0 <= a < b <= len(p.tokens) and p.groups[a] == p.groups[b - 1]):
            continue
        left = neighbors(p, a)[0]
        right = neighbors(p, b - 1)[2]
        yield rules(left, p.tokens[a:b], right, words(e.text))


def count(rows, attacks):
    freq = Counter()
    pos = defaultdict(int)
    support = Counter()
    docs = Counter()
    nposit = nneg = 0
    for did, text, bank in rows:
        p = _pieces(text)
        freq.update(p.tokens)
        docs.update(set(p.tokens))
        seen = set()
        for group in bank_rules(p, bank):
            bit = 1 << nposit
            for k in group:
                pos[k] |= bit
            seen.update(group)
            nposit += 1
        support.update(seen)
    keep = {k for k in pos if support[k] >= 2 or (k[0] == "W" and k[1:] in TYPES)}
    pos = {k: v for k, v in pos.items() if k in keep}
    neg = dict.fromkeys(keep, 0)
    for did, text, bank in rows:
        p = _pieces(text)
        for j, new in distortions(p, did, n=attacks):
            l, w, r = neighbors(p, j)
            for x in ((), (new,), (new, w)):
                bit = 1 << nneg
                for k in rules(l, (w,), r, x):
                    if k in pos:
                        neg[k] |= bit
                nneg += 1
    return nposit, nneg, freq, pos, neg, support, docs


def learn(seen, *, base=4, smooth=10, minimum=4, compact=False):
    nposit, nneg, freq, pos, neg, support, docs = seen

    def allowed(k):
        if k[0] == "W":
            return k[1:] in TYPES or support[k] >= 2
        if compact and k[0] in "PQSU":
            return False
        return support[k] >= minimum

    pool = {k for k in pos if allowed(k)}
    lexical_prior = {"W" + k for k in TYPES if freq[k] < base}
    pool -= lexical_prior
    a = b = 0
    for k in lexical_prior:
        a |= pos.get(k, 0)
        b |= neg.get(k, 0)
    active = set(lexical_prior)
    while True:

        def score(k):
            positive = (pos[k] & ~a).bit_count()
            negative = (neg[k] & ~b).bit_count()
            return positive / (negative + smooth), positive, k

        options = [score(k) for k in pool]
        if not options:
            break
        ratio, gain, k = max(options)
        if not gain:
            break
        pool.remove(k)
        active.add(k)
        a |= pos[k]
        b |= neg[k]
        yield ratio, k, a.bit_count() / nposit, b.bit_count() / nneg, set(active)


class Gate(Skeleton):
    def __init__(self, p, active):
        super().__init__(p)
        self.active = active

    def _links(self, left, seq, right):
        out = 0
        for word in (*seq, right):
            if word and "W" + label(word) in self.active:
                out ^= _digest(self.key, b"node:" + word.encode())
            if any(k in self.active for k in edges(left, word)):
                out ^= _digest(self.key, b"edge:" + left.encode() + b"\0" + word.encode())
            left = word
        return out


def study(rows, dev, out):
    d = count(rows, 96)
    print("positives negatives tokens gates", d[0], d[1], sum(d[2].values()), len(d[3]), flush=True)
    for base, mn, compact in [(3, 3, False), (3, 3, True), (1, 5, False), (8, 4, False)]:
        chosen = {}
        checkpoints = iter([0.92, 0.94, 0.96, 0.98, 0.99, 0.995, 1])
        mark = next(checkpoints)
        records = []
        group = f"fit-{base}-{mn}-{int(compact)}"
        for ratio, k, a, b, active in learn(d, base=base, minimum=mn, compact=compact):
            records.append([round(ratio, 4), k, round(a, 4), round(b, 4)])
            if a >= mark:
                name = f"{group}-{mark:.3f}"
                print(name, len(active), round(a, 4), round(b, 4), flush=True)
                chosen[name] = active
                mark = next(checkpoints, 2)
        (out / f"ranking-{group}.json").write_text(json.dumps(records, ensure_ascii=False))
        for name, active in chosen.items():
            (out / (name + ".rules")).write_text(json.dumps(sorted(active), ensure_ascii=False))
        report = evaluate(
            dev, {name: lambda p, flags=active: Gate(p, flags) for name, active in chosen.items()}
        )
        (out / f"study-{group}.json").write_text(json.dumps(report))


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("root", type=Path)
    a.add_argument("out", type=Path)
    args = a.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    train = list(data(args.root, "train", args.out))
    dev = list(data(args.root, "dev", args.out))
    study(train, dev, args.out)
