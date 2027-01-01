"""Learn a sparse readout from disagreement between edits and a noise channel."""

from __future__ import annotations

import argparse
import json
from bisect import bisect_left
from collections import Counter, defaultdict
from pathlib import Path

from wassermark.meaning_junction import TYPES
from wassermark.meaning_skeleton import Skeleton
from wassermark.meaning_text import _digest, _pieces, words

from .pilot import data, distortions, evaluate, neighbors


def shape(token):
    if not token:
        return "!"
    if token.isdecimal():
        return "#"
    if token.isascii():
        return "A"
    if len(token) < 4:
        return str(len(token))
    return "X"


def matching(a, b):
    if len(a) > 3 and len(b) > 3:
        if a[-2:] == b[-2:]:
            yield "similar2"
        if a[-1] == b[-1]:
            yield "similar1"
        if a[:2] == b[:2]:
            yield "initial2"
    sa, sb = shape(a), shape(b)
    yield "type" + sa + sb
    yield "r" + a
    yield "l" + b
    yield "p" + sb + a
    yield "q" + sa + b


def odd(items):
    return {k for k, v in Counter(items).items() if v % 2}


def rules(l, old, r, new):
    a = odd(old) ^ odd(new)
    b = odd(zip((l, *old), (*old, r))) ^ odd(zip((l, *new), (*new, r)))
    return {"w" + w for w in a} | {rule for x, y in b for rule in matching(x, y)}


def bank_rules(p, edits):
    absolute = []
    for e in edits:
        a = bisect_left(p.starts, e.start)
        b = bisect_left(p.ends, e.end) + 1
        if not (0 <= a < b <= len(p.tokens) and p.groups[a] == p.groups[b - 1]):
            continue
        left = neighbors(p, a)[0]
        right = neighbors(p, b - 1)[2]
        absolute.append((left, p.tokens[a:b], right, words(e.text)))
    for l, old, r, new in absolute:
        yield rules(l, old, r, new)


def count(rows, attacks):
    freq = Counter()
    pos = defaultdict(int)
    neg = defaultdict(int)
    nposit = nneg = 0
    for did, text, bank in rows:
        p = _pieces(text)
        freq.update(p.tokens)
        for group in bank_rules(p, bank):
            bit = 1 << nposit
            for k in group:
                pos[k] |= bit
            nposit += 1
    for k in pos:
        neg[k] = 0
    nneg = 0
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
    return nposit, nneg, freq, dict(pos), dict(neg)


def learn(seen, *, base=10, smooth=6, minimum=4, lexical=2, all_words=True):
    nposit, nneg, freq, pos, neg = seen
    pool = {
        k for k, s in pos.items() if s.bit_count() >= (lexical if k.startswith("w") else minimum)
    }
    if not all_words:
        pool.difference_update(k for k in pos if k.startswith("w") and k[1:] not in TYPES)
    lexical_prior = {"w" + k for k in TYPES if freq[k] < base}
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
            if word and "w" + word in self.active:
                out ^= _digest(self.key, b"node:" + word.encode())
            if any(k in self.active for k in matching(left, word)):
                out ^= _digest(self.key, b"edge:" + left.encode() + b"\0" + word.encode())
            left = word
        return out


def fit(train, dev, out):
    d = count(train, 128)
    print("positives negatives tokens gates", d[0], d[1], sum(d[2].values()), len(d[3]), flush=True)
    for base in (1, 10, 30):
        chosen = {}
        checkpoints = iter([0.75, 0.85, 0.88, 0.90, 0.92, 0.94, 0.96, 0.98, 1.0])
        mark = next(checkpoints)
        records = []
        for ratio, k, a, b, active in learn(d, base=base):
            records.append([round(ratio, 4), k, round(a, 4), round(b, 4)])
            if a >= mark:
                name = f"gate-{base}-{mark:.2f}"
                print(name, len(active), round(a, 4), round(b, 4), flush=True)
                chosen[name] = active
                mark = next(checkpoints, 2)
        chosen[f"gate-{base}-all"] = active
        (out / f"ranking-{base}.json").write_text(json.dumps(records, ensure_ascii=False))
        for name, active in chosen.items():
            (out / (name + ".rules")).write_text(json.dumps(sorted(active), ensure_ascii=False))
        report = evaluate(
            dev, {name: lambda p, flags=active: Gate(p, flags) for name, active in chosen.items()}
        )
        (out / f"study-{base}.json").write_text(json.dumps(report))


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("root", type=Path)
    a.add_argument("out", type=Path)
    args = a.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    train = list(data(args.root, "train", args.out))
    dev = list(data(args.root, "dev", args.out))
    fit(train, dev, args.out)
