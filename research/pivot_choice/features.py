"""Estimate lexical address reachability without marked texts or model logits."""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from time import process_time

import numpy as np
from tokenizers import Tokenizer

from research.diffusion.align import digest
from research.prose_token.fit import TOKENIZER, pairs
from wassermark.wordcode import lexical_text

TRAIN = 16384
BOS = 151700
BASE = BOS + 1


def tokenizer(path):
    if digest(path) != TOKENIZER:
        raise ValueError("unexpected Qwen tokenizer")
    return Tokenizer.from_file(str(path))


def alphabet(canonical):
    return int(sum("а" <= c <= "я" for c in canonical) > sum("a" <= c <= "z" for c in canonical))


def descriptors(tok, text, ids):
    left = [i == 0 or tok.id_to_token(t).startswith("Ġ") for i, t in enumerate(ids)]
    right = left[1:] + [True]
    seen = set()
    lang = alphabet(lexical_text(text))
    for j, t in enumerate(ids):
        side = 0 if j == 0 else (1 if left[j] else 2)
        yield ((lang*3 + side)*2 + int(right[j]))*2 + int(t in seen)
        seen.add(t)


def observed(tok, text):
    """Counterfactual raw prefixes with exactly the same lexical canonicalization as the reader."""
    raw = tok.encode(text, add_special_tokens=False).ids
    decoded = [tok.decode(raw[:i], skip_special_tokens=False) for i in range(len(raw)+1)]
    prefixes = [v.ids for v in tok.encode_batch([lexical_text(t) for t in decoded],
                                               add_special_tokens=False)]
    ids = prefixes[-1]
    if ids != tok.encode(lexical_text(text), add_special_tokens=False).ids:
        raise ValueError("tokenization did not round-trip")
    reached = {}
    for step, a in enumerate(prefixes[:-1], 1):
        b = prefixes[step]
        j = len(a)
        if not decoded[step].endswith("\ufffd") and len(b) > j and b[:j] == a:
            reached.setdefault(j, b[j])
    return ids, [reached.get(j) == t for j, t in enumerate(ids)]


def codes(ids):
    a = b = BOS
    for t in ids:
        yield (t, b*BASE+t, (a*BASE+b)*BASE+t, b, a*BASE+b)
        a, b = b, t


@dataclass
class Model:
    available: np.ndarray
    positions: np.ndarray
    counts: list

    def features(self, tok, text, ids):
        f = np.array(list(descriptors(tok, text, ids)), dtype=int)
        r = (self.available[f]+1)/(self.positions[f]+2)
        c1, c2, c3, d1, d2 = self.counts
        p = []
        n = self.positions.sum()
        for i, j, k, b, ab in codes(ids):
            p1 = c1.get(i, 0) / n
            p2 = (c2.get(j, 0) + 16*p1) / (d1.get(b, 0)+16)
            p.append((c3.get(k, 0)+16*p2) / (d2.get(ab, 0)+16))
        return r, np.asarray(p)

    def save(self, path):
        data = {"available": self.available, "positions": self.positions}
        for j, counter in enumerate(self.counts):
            data[f"k{j}"] = np.fromiter(counter.keys(), dtype=np.int64)
            data[f"v{j}"] = np.fromiter(counter.values(), dtype=np.uint32)
        np.savez(path, **data)

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as data:
            counters = [dict(zip(data[f"k{i}"].tolist(), data[f"v{i}"].tolist(), strict=True))
                        for i in range(5)]
            return cls(data["available"], data["positions"], counters)


def train(tok, corpus):
    rows = pairs(corpus)[0][:TRAIN]
    if len(rows) < TRAIN:
        raise ValueError("too few usable OPUS examples")
    counts = [Counter() for _ in range(5)]
    available = np.zeros(24, dtype=np.int64)
    positions = np.zeros_like(available)
    for i, row in enumerate(rows, 1):
        for text in row:
            ids, live = observed(tok, text)
            for c, f, a in zip(codes(ids), descriptors(tok, text, ids), live, strict=True):
                for counter, key in zip(counts, c, strict=True):
                    counter[key] += 1
                positions[f] += 1
                available[f] += int(a)
        if i % 4096 == 0:
            print("trained", i, flush=True)
    return Model(available, positions, counts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("tokenizer", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    t = process_time()
    model = train(tokenizer(args.tokenizer), args.corpus)
    model.save(args.out)
    print("seconds", round(process_time()-t, 3), "reachability",
          model.available.sum(), model.positions.sum(), flush=True)


if __name__ == "__main__":
    main()
