"""Fit a one-bit projection on the independent S113b training differences."""
from __future__ import annotations

from collections import Counter, defaultdict
from functools import reduce
from hashlib import sha256
import json
from operator import xor
from pathlib import Path
import sys


SHA = "6e6a825828d727f40be5f0584a3d73a13f82681ae48ba392b9e8999eb269e08e"


def subsets(features):
    return [reduce(xor, (1 << x for x in row), 0) for row in features]


def best(rows, width):
    """Maximise odd intersections, then minimise active bits, then integer value."""
    hist = Counter(rows)
    def score(i):
        return sum(n for r, n in hist.items() if (r & i).bit_count() & 1)
    if width <= 18:
        return max(range(1 << width), key=lambda x: (score(x), -x.bit_count(), -x))
    # Deterministic coordinate descent for unusually large components.
    x = 0
    while True:
        y = max([x] + [x ^ (1 << i) for i in range(width)],
                key=lambda v: (score(v), -v.bit_count(), -v))
        if x == y:
            return x
        x = y


def learned_words(examples):
    articles = defaultdict(set)
    for doc, _, row in examples:
        for word in row:
            articles[word].add(doc)
    names = {w for w, a in articles.items() if len(a) >= 2}
    adjacent = defaultdict(set)
    for _, _, row in examples:
        atoms = names.intersection(row)
        for word in atoms:
            adjacent[word].update(atoms)
    selected, sizes = [], []
    while names:
        connected = set()
        queue = {min(names)}
        while queue:
            connected.update(queue)
            queue = set.union(*(adjacent[w] for w in queue)) - connected
        names -= connected
        index = {x: j for j, x in enumerate(sorted(connected))}
        rows = subsets([[index[w] for w in row if w in index] for _, _, row in examples])
        mask = best(rows, len(connected))
        selected.extend(word for word, j in index.items() if mask & (1 << j))
        sizes.append(len(connected))
    return sorted(selected), sorted(sizes)


def fit(train, test):
    def evaluate(rule):
        return [sum(sum(map(rule, row)) % 2 for _, _, row in data) for data in (train, test)]

    threshold = {}
    for size in range(1, 16):
        for direction in ("long", "short"):
            threshold[f"{direction}{size}"] = evaluate(lambda x: (len(x) >= size) == (direction == "long"))
    rows = subsets([[min(len(w), 10)-1 for w in row] for _, _, row in train])
    mask = best(rows, 10)
    words, components = learned_words(train)
    lookup = frozenset(words)
    return dict(n=[len(train), len(test)], docs=[len({d for d, _, _ in x}) for x in (train, test)],
                threshold=threshold, optimum=max(threshold, key=lambda x: threshold[x][0]),
                length_mask=mask,
                lengths=evaluate(lambda w: bool((1 << (min(len(w), 10)-1)) & mask)),
                components=components, vocabulary=words, lexical=evaluate(lookup.__contains__))


def main(source, output):
    raw = source.read_bytes()
    if sha256(raw).hexdigest() != SHA:
        raise ValueError("unexpected S113b training data")
    rows = json.loads(raw)
    known = set(list(dict.fromkeys(d for d, _, _ in rows))[:100])
    first = fit([r for r in rows if r[0] in known], [r for r in rows if r[0] not in known])
    all_docs = fit(rows, [])
    data = {"sha256": SHA, "first": first, "all": all_docs}
    output.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")
    for run in (first, all_docs):
        print({k: v for k, v in run.items() if k != "threshold"})
        print("Thresholds", run["optimum"], run["threshold"][run["optimum"]], run["threshold"]["long4"])


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
