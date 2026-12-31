"""Fit an ordinary Russian Wikipedia class LM. No evaluation labels as inputs."""

from __future__ import annotations

import argparse
import time
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq

from wassermark.meaning_syntax import _morphology

from .model import BOUNDARY, CATEGORIES, Mapper, normal, store, terms


def corpus(source, n):
    left = n
    for block in pq.ParquetFile(source).iter_batches(batch_size=512, columns=["text"]):
        for text in block.column(0).to_pylist():
            yield text
            left -= 1
            if left == 0:
                return


def train(source, output, n):
    t0 = time.monotonic()
    frequencies = Counter()
    for doc in corpus(source, n):
        frequencies.update(normal(w) for w in terms(doc) if w.isalpha())
    morph = _morphology()
    frequent = [
        w for w, _ in frequencies.most_common(1000) if morph.parse(w)[0].tag.POS in CATEGORIES
    ][:100]
    mapper = Mapper(frequent)
    print(
        "frequent",
        len(frequent),
        "forms",
        len(frequencies),
        "sec",
        round(time.monotonic() - t0, 1),
        flush=True,
    )
    del frequencies
    ids = {"#None": 0, BOUNDARY: 1}
    uni, bi, tri = Counter(), Counter(), Counter()
    for index, doc in enumerate(corpus(source, n)):
        symbols = [mapper.convert(w) for w in terms(doc)]
        s = [ids[BOUNDARY]] + [ids.setdefault(w, len(ids)) for w in symbols] + [ids[BOUNDARY]]
        uni.update(s)
        bi.update((a, b) for a, b in zip(s, s[1:]))
        tri.update((a, b, c) for a, b, c in zip(s, s[1:], s[2:]))
        if (index + 1) % 5000 == 0:
            print(index + 1, len(ids), len(tri), round(time.monotonic() - t0, 2), flush=True)
    v = len(ids)
    data = dict(
        frequent=frequent,
        names=list(ids),
        unigram=[uni[i] for i in range(v)],
        bigram={a * v + b: z for (a, b), z in bi.items()},
        trigram={(a * v + b) * v + c: z for (a, b, c), z in tri.items() if z >= 2},
    )
    store(data, output)
    print(
        "words+punctuation",
        sum(uni.values()),
        "classes",
        v,
        "kept",
        len(data["trigram"]),
        "size",
        output.stat().st_size,
        "seconds",
        round(time.monotonic() - t0, 1),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--n", type=int, default=30000)
    train(**vars(p.parse_args()))
