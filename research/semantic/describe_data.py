"""Descriptive audit of lexical changes and encoder truncation, no key needed."""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re

import numpy as np
from tokenizers import Tokenizer

from prepare import load


def words(text):
    return re.findall(r"[^\W_]+", text.casefold(), flags=re.UNICODE)


def summarize(population, alternate):
    dice = []
    same_bag = same_order = 0
    for _, row in population:
        a, b = words(row["en"]), words(row[alternate])
        assert a and b
        ca, cb = Counter(a), Counter(b)
        same_order += a == b
        same_bag += ca == cb
        dice.append(2 * (ca & cb).total() / (len(a) + len(b)))
    return {
        "pair": ["en", alternate],
        "identical_sequence": same_order, "identical_multiset": same_bag,
        "dice_p05_p50_p95": np.quantile(dice, [0.05, 0.50, 0.95]).tolist(),
    }


def audit(data, cache, model):
    path = model / "tokenizer.json"
    assert hashlib.sha256(path.read_bytes()).hexdigest() == "2c3387be76557bd40970cec13153b3bbf80407865484b209e655e5e4729076b8"
    tokenizer = Tokenizer.from_file(str(path))
    tokenizer.no_truncation()
    tokenizer.no_padding()
    out = {}
    for dataset, cut, alt in [("multi30k", 16_000, "alt"), ("paws", 12_000, "para")]:
        rows = load(data, dataset)
        manifest = json.loads((cache / dataset / "manifest.json").read_text())
        assert len(rows) == manifest["n"]
        assert hashlib.sha256(json.dumps(rows, ensure_ascii=False).encode()).hexdigest() == manifest["inputs_sha256"]
        count = (len(rows) - cut) // 12 * 12
        test = rows[cut:cut + count]
        stats = {"input": manifest, "n_items": len(test), "n_lists": len(test)//12}
        stats.update(summarize(test, alt))
        stats["token_lengths"] = {}
        for field in test[0][1]:
            lens = np.array([len(tokenizer.encode(row[field]).ids) for _, row in test])
            stats["token_lengths"][field] = {
                "p05_p50_p95": np.quantile(lens, [0.05, 0.50, 0.95]).tolist(),
                "max": int(lens.max()), "above_128": int((lens > 128).sum()),
            }
        out[dataset] = stats
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "cache", "model", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    args.output.write_text(json.dumps(audit(args.data, args.cache, args.model), indent=2) + "\n")
