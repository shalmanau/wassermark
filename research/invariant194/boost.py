"""One more layer, trained only on still indistinguishable alternatives."""

from __future__ import annotations

import argparse
import json
from bisect import bisect_left
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

from wassermark.meaning_invariant import _RULES, Invariant, _active
from wassermark.meaning_text import _digest, _pieces, words

from .pilot import data, distortions, neighbors
from .refine import edges, label, odd


def delta(l, old, r, new):
    """Odd differences of ordinary word and directed edge identities."""
    return frozenset((w,) for w in odd(old) ^ odd(new)) | (
        odd(zip((l, *old), (*old, r))) ^ odd(zip((l, *new), (*new, r)))
    )


def observed(feature):
    if len(feature) == 1:
        return "W" + label(feature[0]) in _RULES
    return _active(*feature)


def unary(word):
    yield "W" + label(word)
    if len(word) >= 5:
        yield "F" + word[:4]
        yield "H" + word[-4:]
        yield "K" + word[-3:]


def rules(diff):
    answers = set()
    for feature in diff:
        if len(feature) == 1:
            answers.update(unary(feature[0]))
        else:
            answers.update(edges(*feature))
    return answers


def residual(p, bank):
    classes = defaultdict(set)
    for e in bank:
        a = bisect_left(p.starts, e.start)
        b = bisect_left(p.ends, e.end) + 1
        if not (0 <= a < b <= len(p.tokens) and p.groups[a] == p.groups[b - 1]):
            continue
        row = delta(neighbors(p, a)[0], p.tokens[a:b], neighbors(p, b - 1)[2], words(e.text))
        visible = frozenset(v for v in row if observed(v))
        group = p.groups[a]
        entry = classes[group, visible]
        if not visible:
            entry.add(frozenset())
        entry.add(row)
    for group in classes.values():
        for left, right in combinations(group, 2):
            yield rules(left ^ right)


def count(rows, attacks):
    pos = defaultdict(int)
    support = Counter()
    nposit = nneg = 0
    for did, text, bank in rows:
        p = _pieces(text)
        seen = set()
        for group in residual(p, bank):
            bit = 1 << nposit
            for key in group:
                pos[key] |= bit
            seen.update(group)
            nposit += 1
        support.update(seen)
    keep = {k for k in pos if support[k] >= 2}
    pos = {k: v for k, v in pos.items() if k in keep}
    neg = dict.fromkeys(keep, 0)
    for did, text, bank in rows:
        p = _pieces(text)
        for j, new in distortions(p, did, n=attacks):
            l, w, r = neighbors(p, j)
            for x in ((), (new,), (new, w)):
                bit = 1 << nneg
                nneg += 1
                diff = delta(l, (w,), r, x)
                if any(observed(z) for z in diff):
                    continue
                for key in rules(diff):
                    if key in neg:
                        neg[key] |= bit
    return nposit, nneg, pos, neg, support


def learn(matrix, minimum, smooth):
    nposit, nneg, pos, neg, support = matrix
    pool = {k for k in pos if support[k] >= minimum}
    a = b = 0
    active = set()
    while pool:

        def score(k):
            positive = (pos[k] & ~a).bit_count()
            negative = (neg[k] & ~b).bit_count()
            return positive / (negative + smooth), positive, k

        ratio, gain, k = max(score(x) for x in pool)
        if not gain:
            break
        pool.remove(k)
        active.add(k)
        a |= pos[k]
        b |= neg[k]
        yield ratio, k, a.bit_count() / nposit, b.bit_count() / nneg, set(active)


class Boost(Invariant):
    def __init__(self, p, extra):
        super().__init__(p)
        self.extra = extra

    def _links(self, left, seq, right):
        out = super()._links(left, seq, right)
        for word in (*seq, right):
            if word and not observed((word,)) and any(k in self.extra for k in unary(word)):
                out ^= _digest(self.key, b"node:" + word.encode())
            if not _active(left, word) and any(k in self.extra for k in edges(left, word)):
                out ^= _digest(self.key, b"edge:" + left.encode() + b"\0" + word.encode())
            left = word
        return out


def train(root, out):
    all_rows = [x for c in ("train", "dev", "monitor", "test", "news") for x in data(root, c, out)]
    assert len({doc for doc, *_ in all_rows}) == len(all_rows)
    matrix = count(all_rows, 96)
    print(
        "competing pairs, corruptions, candidates", matrix[0], matrix[1], len(matrix[2]), flush=True
    )
    for minimum, smooth in [(2, 8), (3, 20), (5, 30)]:
        results = []
        old = None
        last = None
        limit = iter([0.02, 0.04, 0.06, 0.08, 0.10, 0.12, 0.15])
        target = next(limit)
        for ratio, kind, a, b, active in learn(matrix, minimum, smooth):
            results.append([round(ratio, 5), kind, round(a, 5), round(b, 5)])
            while b > target:
                if old and old != last:
                    name = f"residual-{minimum}-{round(target * 100)}"
                    (out / (name + ".plus")).write_text(
                        json.dumps(sorted(old), ensure_ascii=False) + "\n"
                    )
                    print(name, len(old), results[-2][2:], flush=True)
                    last = old
                target = next(limit, 2)
            if target > 1:
                break
            old = active
        (out / f"boost-{minimum}.json").write_text(json.dumps(results, ensure_ascii=False))


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("root", type=Path)
    a.add_argument("base", type=Path)
    a.add_argument("--train", action="store_true")
    a.add_argument("--models", nargs="+")
    a.add_argument("--seeds", type=int, default=3)
    args = a.parse_args()
    if args.train:
        train(args.root, args.base)
    if args.models:
        from .search import evaluate

        def factory(name):
            extra = frozenset(json.loads((args.base / (name + ".plus")).read_text()))
            return lambda p: Boost(p, extra)

        rows = [
            row
            for subset in ("monitor", "test", "news")
            for row in data(args.root, subset, args.base)
        ]
        evaluate(rows, args.models, args.base, args.seeds, factory=factory)
