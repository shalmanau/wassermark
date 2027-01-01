"""One fixed receiver per strategy. Forward graph edges come from plain text."""

import json
from hashlib import shake_128
from functools import lru_cache

from wassermark.meaning_text import words
from research.mixtures212.algebra import parity
from research.mixtures212.probe import Variant
from research.mixtures212.voices import entries
from .walks import next_parts


@lru_cache(maxsize=16384)
def code(s):
    return int.from_bytes(
        shake_128(b"prose/214/trace" + s.encode()).digest(16), "little"
    )


def label(s):
    return " ".join(words(s))


def path(initial, F, depth):
    x = initial
    yield x
    for _ in range(depth):
        children = next_parts(F(x))
        if len(children) != 1:
            break
        x = children[0]
        yield x


def colour(s, F, method, depth=2):
    if method.startswith("end:"):
        return parity(reduce_to(t, method[4:]) for t in view(s, F, depth))
    vs = list(path(s, F, depth))
    if method == "min":
        return min(code(label(t)) for t in vs)
    if method == "last":
        return code(label(vs[-1]))
    for j in range(len(vs)):
        if vs[j] in vs[:j]:
            return min(code(label(v)) for v in vs[vs.index(vs[j]) : j])
    if method == "cycle":
        return 0
    if method == "near":
        if len(vs) > 1 and label(vs[-2]) == label(vs[-1]):
            return code(label(vs[-1]))
        return 0
    if method == "anchor":
        return min(code(label(t)) for t in vs)
    raise ValueError(method)


def read(t, F, method, depth=2):
    return parity(colour(z, F, method, depth) for z in next_parts(t))


def table(docs, paths):
    edges = {}

    def add(s, t):
        s = " ".join(s.split())
        assert s not in edges or t == edges[s]
        edges[s] = t

    for doc in docs:
        for vs, _, _ in entries(doc):
            for v in vs:
                add(v["text"], v["after"])
    for p in paths:
        for line in p.read_text().splitlines():
            add(*json.loads(line))
    return edges


def rows(doc, F, method, depth=2):
    groups = []
    for vs, gap, last in entries(doc):
        group = []
        for j, v in enumerate(vs):
            a = read(v["text"], F, method, depth)
            b = read(v["after"], F, method, depth)
            group.append(Variant(j, a, a ^ b, v["cost"]))
        groups.append(group)
    return groups


def view(s, F, depth):
    frontier = (s,)
    for _ in range(depth):
        frontier = tuple(c for t in frontier for c in next_parts(F(t)))
    return frontier


def selected(s, k):
    w = words(s)
    if k == "all":
        return w
    if k == "ends":
        return w[:2] + w[-2:]
    if k.startswith("head"):
        return w[: int(k[4:])]
    if k.startswith("tail"):
        return w[-int(k[4:]) :]
    if k.startswith("open"):
        return tuple(a for a in w if len(a) > int(k[4:]))
    if k.startswith("small"):
        return tuple(a for a in w if len(a) <= int(k[5:]))
    if k.startswith("prefix"):
        return tuple(a[: int(k[6:])] for a in w)
    if k == "sort":
        return tuple(sorted(w))
    raise ValueError(k)


def reduce_to(text, signature):
    if signature == "rank":
        from research.mixtures212.voices import value

        return value(text, "rank")
    return code(" ".join(selected(text, signature)))
