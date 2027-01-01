"""Generate and score surplus lexical options with coarse grammar metadata."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from collections import Counter
import json
import sys
from time import perf_counter

from wassermark import meaning_substitute as sub
from wassermark.meaning_native import _resources, _span_key, _protected_blocks
from wassermark.meaning_syntax import _TOKEN, _load, parse_session
from wassermark.meaning_editor import sentences
from wassermark.meaning_text import Edit
from .baselines import dataset


def region(seq, a, b):
    start = next((k for k, m in enumerate(seq) if m.start() == a), None)
    stop = next((k + 1 for k, m in enumerate(seq) if m.end() == b), None)
    if start is not None and stop is not None and start < stop:
        return start, stop


def collapse(t, i, j):
    outside = []
    inside = []

    def index(k):
        return k if k < i else i if k < j else k + 1 - (j - i)

    for k, n in enumerate(t):
        if i <= k < j:
            if not i <= n.head < j:
                inside.append((index(n.head), n.rel, n.pos, n.feats, n.lemma))
            continue
        if n.pos == "PUNCT":
            continue
        outside.append((index(n.head), n.rel, n.pos, n.feats, n.lemma))
    return outside, inside


def difference(parser, s, left, right, new):
    first = tuple(_TOKEN.finditer(s))
    target = s[:left] + new + s[right:]
    second = tuple(_TOKEN.finditer(target))
    a = region(first, left, right)
    b = region(second, left, left + len(new))
    if not a or not b or a[0] != b[0]:
        return
    t = parser.parse(tuple(m[0] for m in first))
    u = parser.parse(tuple(m[0] for m in second))
    if not u or not t:
        return
    g, l = collapse(t, *a)
    q, r = collapse(u, *b)
    if len(l) != len(r) or len(l) != 1:
        return
    x, y = l[0], r[0]
    return dict(
        equal=g == q,
        same=x[:4] == y[:4],
        link=x[:2] == y[:2],
        oldpos=x[2],
        newpos=y[2],
        oldrel=x[1],
        newrel=y[1],
        oldfeats=x[3],
        newfeats=y[3],
        s=s,
        t=target,
    )


def run(root, inp, base, out):
    bank = sub._load(root)
    graph = _resources(root).graph
    parser = _load("ru", (root / "parser").resolve())
    records = []
    for doc, text in dataset(inp):
        cache = json.loads((base / (doc + ".json")).read_text())["bank"]
        known = {_span_key(text, Edit(**e)) for e in cache}
        blocked = _protected_blocks(text)
        messages = list(sentences(text))
        tic = perf_counter()
        count = 0
        with parse_session():
            for op in sub._options(text, bank, graph, floor=1.5):
                key = _span_key(text, Edit(op.start, op.end, op.new))
                if key in known or any(blocked[op.start : op.end]):
                    continue
                known.add(key)
                ctx = sub._context(bank, op)
                risk = sub._risk(bank, graph, op, ctx)
                if risk < 0.25 and op.edge.trust < 2:
                    continue
                off, s = next((k, m) for k, m in messages if k <= op.start < op.end <= k + len(m))
                tree = difference(parser, s, op.start - off, op.end - off, op.new)
                if not tree:
                    continue
                back = replace(
                    op,
                    old=op.new,
                    new=op.old,
                    edge=replace(op.edge, old=tuple(op.edge.new.split()), new=" ".join(op.edge.old)),
                )
                reverse = sub._risk(bank, graph, back, sub._context(bank, back))
                a, b = sub._key(op)
                f, n = bank.evidence.get((a, b), (0, 0))
                g, m = bank.evidence.get((b, a), (0, 0))
                row = dict(
                    doc=doc,
                    start=op.start,
                    end=op.end,
                    old=op.old,
                    new=op.new,
                    key=(a, b),
                    safe=sub._safe(op, graph),
                    guard=sub._guard(op, graph),
                    compatible=sub._compatible(bank, op, graph),
                    attested=sub._attested(bank, op, graph),
                    trust=op.edge.trust,
                    risk=risk,
                    reverse=reverse,
                    count=op.edge.count,
                    prior=op.edge.prior,
                    entail=op.edge.entail,
                    f=f,
                    n=n,
                    g=g,
                    m=m,
                    left=op.left,
                    right=op.right,
                    ctx=ctx,
                    **tree,
                )
                records.append(row)
                count += 1
        print(doc, count, round(perf_counter() - tic, 2), flush=True)
    with out.open("w") as stream:
        for x in records:
            print(json.dumps(x, ensure_ascii=False), file=stream)
    for threshold in (0.3, 0.4, 0.5, 0.6, 0.7, 0.8):
        v = [x for x in records if x["risk"] >= threshold]
        w = [x for x in v if x["same"] and x["equal"]]
        print(threshold, len(v), len(w), Counter(x["oldpos"] for x in w))


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
