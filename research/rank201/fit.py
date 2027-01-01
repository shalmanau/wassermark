"""Lazy greedy selection of bundles of rows over the binary field."""

import argparse
from bisect import bisect_left
from collections import defaultdict, Counter
import heapq
import json
from pathlib import Path

from research.invariant194.pilot import data, distortions, neighbors
from wassermark.meaning_text import _pieces, words, _Profile, SEED
from wassermark.meaning_boundary import columns
from wassermark.meaning_junction import TYPES
from .observe import delta


class Rank:
    def __init__(self):
        self.pivots = {}

    def add(self, v):
        while v:
            k = v.bit_length()
            if k not in self.pivots:
                self.pivots[k] = v
                return 1
            v ^= self.pivots[k]
        return 0

    def gain(self, rows, commit=False):
        before = self.pivots
        if not commit:
            self.pivots = before.copy()
        added = sum(self.add(v) for v in rows)
        self.pivots = before
        return added


def build(corpus, sample, disjoint=False):
    bundles = defaultdict(list)
    support = Counter()
    freq = Counter()
    noise = Counter()
    total = 0
    for did, t, bank in corpus:
        p = _pieces(t)
        freq.update(p.tokens)
        flags = set()
        grouped = defaultdict(list)
        if disjoint:
            tail = -2
            selected = []
            cols, details = columns(_Profile(p, False, SEED), bank, 160)
            for choice, e in sorted(
                zip(cols, details), key=lambda x: (x[0].end, x[0].cost, -x[0].start)
            ):
                if choice.start >= tail:
                    selected.append(e)
                    tail = choice.end
            bank = selected
        for e in bank:
            a = bisect_left(p.starts, e.start)
            b = bisect_left(p.ends, e.end) + 1
            if not 0 <= a < b <= len(p.tokens) or p.groups[a] != p.groups[b - 1]:
                continue
            local = delta(
                neighbors(p, a)[0], p.tokens[a:b], neighbors(p, b - 1)[2], words(e.text)
            )
            grouped[p.groups[a]].append(local)
        for group, variants in grouped.items():
            events = defaultdict(lambda: defaultdict(int))
            for j, features in enumerate(variants):
                for gate, detail in features:
                    events[gate][detail] |= 1 << j
            flags.update(events)
            for gate, d in events.items():
                bundles[gate].append(((did, group), tuple(sorted(set(d.values())))))
        support.update(flags)
        for j, w in distortions(p, did, sample):
            l, cur, r = neighbors(p, j)
            for replacement in ((), (w,), (w, cur)):
                noise.update({g for g, v in delta(l, (cur,), r, replacement)})
                total += 1
    return bundles, support, freq, noise, total


def learn(parts, minimum, smooth, base=3, budget=1.0):
    bundles, support, freq, noise, total = parts
    known = defaultdict(Rank)

    def gain(g, commit=False):
        return sum(known[key].gain(mask, commit) for key, mask in bundles[g])

    def weight(g):
        return smooth + noise[g]

    active = set()
    rank = spent = 0
    for token in sorted(TYPES):
        if freq[token] < base:
            g = "W" + token
            active.add(g)
            rank += gain(g, True)
            spent += noise[g]
    heap = []
    for g in sorted(bundles):
        if g in active or support[g] < minimum:
            continue
        n = gain(g)
        if n:
            heap.append((-n / weight(g), -n, g))
    heapq.heapify(heap)
    while heap:
        negative, count, g = heapq.heappop(heap)
        n = gain(g)
        if not n:
            continue
        if -count != n:
            heapq.heappush(heap, (-n / weight(g), -n, g))
            continue
        if spent + noise[g] > total * budget:
            break
        rank += gain(g, True)
        active.add(g)
        spent += noise[g]
        yield g, rank, spent / total, active


def run(root, dir, sample, disjoint=False):
    dir.mkdir(exist_ok=True, parents=True)
    corpus = list(data(root, "train", dir)) + list(data(root, "dev", dir))
    assert len({x[0] for x in corpus}) == len(corpus) == 158
    parts = build(corpus, sample, disjoint)
    print(
        "built",
        len(parts[0]),
        sum(len(row) for row in parts[0].values()),
        parts[-1],
        flush=True,
    )
    saved = {}
    for m, s in ((3, 2), (4, 7), (2, 3)):
        cutoffs = iter([0.08, 0.12, 0.16, 0.20, 0.25, 0.30, 0.40, 0.55, 0.70])
        nextval = next(cutoffs)
        for g, rank, loss, rules in learn(parts, m, s):
            if loss >= nextval:
                label = f"{int(disjoint)}-{m}-{s}-{int(100 * nextval)}"
                print(label, len(rules), g, rank, round(loss, 4), flush=True)
                saved[label] = sorted(rules)
                nextval = next(cutoffs, 2)
    (dir / f"presets{int(disjoint)}.json").write_text(
        json.dumps(saved, ensure_ascii=False)
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("dir", type=Path)
    p.add_argument("--sample", type=int, default=128)
    p.add_argument("--disjoint", action="store_true")
    run(**vars(p.parse_args()))
