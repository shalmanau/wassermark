"""Attested grammatical contexts for phrases and lemmas in the reference shard."""

from __future__ import annotations

import argparse
from collections import defaultdict, Counter
import gzip
from hashlib import sha256
import json
from pathlib import Path
import time

import pymorphy3

from wassermark.meaning_substitute import _tag, _shapes, _norm, FILE
from .train import corpus, tokenize


def inventory(asset):
    with gzip.open(asset / FILE, "rt", encoding="utf-8") as f:
        bank = json.load(f)
    keys = {style + e for style, a, b, *rest in bank["prior"] for e in (a, b)}
    vocab = bank["profile"][0]
    return keys, vocab


def prepare(keys, forms):
    m = pymorphy3.MorphAnalyzer()
    vocab = ["", "123", "1234"] + forms[1:]
    idx = {w: i for i, w in enumerate(vocab)}
    tags = []
    lex = []
    phrase = defaultdict(list)
    for k in sorted(keys):
        if k.startswith("P"):
            t = tuple(idx.get(w, -1) for w in k[1:].split())
            if -1 not in t:
                phrase[t[0]].append((t, k))
    for w in vocab:
        q = m.parse(w) if w and w[0].isalpha() else None
        tags.append(_tag(w, lambda s: q))
        key = "L" + _norm(q[0].normal_form) if q else ""
        lex.append(key if key in keys else None)
    return idx, tags, lex, phrase


def train(wiki, train_path, asset):
    started = time.monotonic()
    keys, vocab = inventory(asset)
    print(
        "inventory",
        len(keys),
        len(vocab),
        round(time.monotonic() - started, 2),
        flush=True,
    )
    idx, tags, lex, phrase = prepare(keys, vocab)
    print("morph", len(tags), round(time.monotonic() - started, 2), flush=True)
    evidence = {
        key: [0] + [Counter() for _ in range(len(_shapes(0, 0, 0, 0)) + 1)]
        for key in keys
    }

    def add(key, t, i, j):
        z = evidence[key]
        z[0] += 1
        z[-1][wiki_domain] += 1
        for n, s in enumerate(_shapes(t[i - 2], t[i - 1], t[j], t[j + 1]), 1):
            z[n][s] += 1

    lookup = idx.get
    accents = [idx.get(".", 0)] * 2
    import pyarrow.parquet as pq

    last_nmt = pq.ParquetFile(train_path).metadata.num_rows
    for n, s in enumerate(corpus(train_path, wiki), 1):
        wiki_domain = int(n > last_nmt)
        ids = tuple(
            accents
            + [
                lookup(w, 0) if not w.isdigit() else 2 if len(w) == 4 else 1
                for w in tokenize(s)
            ]
            + accents
        )
        codes = [tags[i] for i in ids]
        for i in range(2, len(ids) - 2):
            k = ids[i]
            if lex[k]:
                add(lex[k], codes, i, i + 1)
            if k in phrase:
                for span, key in phrase[k]:
                    if ids[i : i + len(span)] == span:
                        add(key, codes, i, i + len(span))
        if n % 200000 == 0:
            print(n, round(time.monotonic() - started, 2), flush=True)
    profile = {
        k: [a] + [{str(v): n for v, n in sorted(c.items()) if n >= 2} for c in seq]
        for k, (a, *seq) in sorted(evidence.items())
        if a >= 6
    }
    return profile


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    for arg in ("train", "wiki", "asset", "output"):
        cli.add_argument(arg, type=Path)
    opt = cli.parse_args()
    profile = train(opt.wiki, opt.train, opt.asset)
    payload = gzip.compress(
        json.dumps(profile, ensure_ascii=False, separators=(",", ":")).encode(),
        compresslevel=5,
        mtime=0,
    )
    opt.output.write_bytes(payload)
    print(len(profile), len(payload), sha256(payload).hexdigest())
