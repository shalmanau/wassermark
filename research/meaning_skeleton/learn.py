"""Estimate which surface types distinguish choices on independent articles."""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import time

import pyarrow.parquet as pq

from wassermark.meaning_editor import Editor
from wassermark.meaning_native import propose
from wassermark.meaning_text import words, WORD_RE


def articles(path):
    i = 0
    for block in pq.ParquetFile(path).iter_batches(1024, columns=["id", "text"]):
        for d in block.to_pylist():
            i += 1
            if i <= 14000:
                continue
            if i > 20000:
                return
            t = d["text"]
            if len(t) < 2500:
                continue
            seq = list(WORD_RE.finditer(t[:13500]))
            if len(seq) >= 500:
                yield d["id"], t[: seq[min(1000, len(seq)) - 1].end()]


def labels(s):
    if s.isnumeric():
        yield "#"
    elif s.isalpha() and len(s) <= 30:
        yield s
        if len(s) >= 6:
            yield "-" + s[-3:]
            yield s[:4] + "-"


def build(path, models, n):
    editor = Editor(models, threads=1)
    ids = []
    types, events, docs = Counter(), Counter(), Counter()
    start = time.monotonic()
    for did, text in articles(path):
        ids.append(did)
        types.update(k for w in words(text) for k in labels(w))
        pools = propose(editor, text)
        used = set()
        for vals in pools.values():
            for e in vals:
                old, new = words(text[e.start : e.end]), words(e.text)
                # Positions where two equally long expressions differ are
                # discriminative. For unequal lengths count only changed words.
                if len(old) == len(new):
                    news = set(w for a, b in zip(old, new) if a != b for w in (a, b))
                else:
                    news = set(Counter(old) - Counter(new)) | set(Counter(new) - Counter(old))
                for w in news:
                    for key in labels(w):
                        used.add((e.start, key))
        events.update(k for _, k in used)
        docs.update(set(k for _, k in used))
        if len(ids) % 12 == 0:
            print(len(ids), len(events), round(time.monotonic() - start, 1), flush=True)
        if len(ids) == n:
            break
    assert len(ids) == n
    return dict(ids=ids, rows=[[k, events[k], docs[k], types[k]] for k in sorted(events)])


def prune(data, threshold=0.05, support=2, *, suffix=True, prefix=False):
    return [
        k
        for k, e, d, a in data["rows"]
        if d >= support
        and e / (a + 6) >= threshold
        and (prefix or not k.endswith("-"))
        and (suffix or not k.startswith("-"))
    ]


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("models", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--n", type=int, default=144)
    a = p.parse_args()
    res = build(a.source, a.models, a.n)
    a.out.write_text(json.dumps(res, ensure_ascii=False) + "\n")
    print(len(prune(res)), hashlib.sha256(a.out.read_bytes()).hexdigest())
