"""Estimate local collocation counts from fixed public shards, before testing."""

from __future__ import annotations

import argparse
from collections import Counter
import gzip
import json
from pathlib import Path
import re
import time

import pyarrow.parquet as pq

TOKENS = re.compile(r"[а-яё]+(?:-[а-яё]+)*|[a-z]+|\d+|[^\s]", re.I)
WIKI_FIRST, WIKI_LAST = 14_000, 35_000


def corpus(train: Path, wiki: Path):
    for batch in pq.ParquetFile(train).iter_batches(
        columns=["original"], batch_size=2000
    ):
        yield from batch.column(0).to_pylist()
    at = 0
    for batch in pq.ParquetFile(wiki).iter_batches(columns=["text"], batch_size=1000):
        left = max(0, WIKI_FIRST - at)
        right = min(batch.num_rows, WIKI_LAST - at)
        if right > left:
            yield from batch.column(0).slice(left, right - left).to_pylist()
        at += batch.num_rows
        if at >= WIKI_LAST:
            break


def norm(t):
    return t.lower().replace("ё", "е")


def tokenize(text):
    return TOKENS.findall(norm(text))


def scan(train, wiki, out):
    t0 = time.monotonic()
    uni = Counter()
    for i, rec in enumerate(corpus(train, wiki)):
        uni.update(tokenize(rec))
    for k in list(uni):
        if uni[k] < 6 or (len(k) > 1 and not re.fullmatch(r"[а-я-]+", k)):
            del uni[k]
    forms = [""] + sorted(uni)
    lookup = {w: i for i, w in enumerate(forms)}
    print(
        "vocab",
        i + 1,
        len(uni),
        sum(uni.values()),
        round(time.monotonic() - t0, 2),
        flush=True,
    )
    bypair = Counter()
    k = len(forms)
    for rec in corpus(train, wiki):
        words = [lookup.get(t, 0) for t in tokenize(rec)]
        bypair.update(a * k + b for a, b in zip(words, words[1:]) if a and b)
    print(
        "bigrams",
        len(bypair),
        sum(bypair.values()),
        round(time.monotonic() - t0, 2),
        flush=True,
    )
    profile = [{} for _ in forms]
    for key, count in bypair.items():
        if count >= 2:
            a, b = divmod(key, k)
            profile[a][b] = count
    with gzip.open(out, "wt", encoding="utf-8", compresslevel=3) as f:
        json.dump(
            [forms, [uni[w] for w in forms], profile],
            f,
            ensure_ascii=False,
            separators=(",", ":"),
        )
    print("saved", out.stat().st_size, round(time.monotonic() - t0, 2), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("train", type=Path)
    cli.add_argument("wiki", type=Path)
    cli.add_argument("output", type=Path)
    opt = cli.parse_args()
    scan(opt.train, opt.wiki, opt.output)
