"""Independent orbit enumeration and the S4c short-format pilot."""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
from math import factorial
from pathlib import Path

import numpy as np

from research.payload.live import inputs
from wassermark import wide_list as w
from .pilot import evaluate, HERE


def moves():
    result = set()
    for i, j in itertools.product(range(13), repeat=2):
        a = list(range(13))
        a.insert(j, a.pop(i))
        result.add(tuple(a))
    return np.asarray(sorted(result), dtype=np.int16)


def ranks(x):
    answer = np.zeros(len(x), dtype=np.int64)
    for i in range(12):
        digit = np.count_nonzero(x[:, i, None] > x[:, i + 1:], axis=1)
        answer += factorial(12 - i) * digit
    return answer


def exhaustive():
    n = 13
    all_moves = moves()
    book = w._book(n)
    if len(all_moves) != 145 or book.shape != (65793, 13):
        raise ArithmeticError("wrong number of centers or moves")
    all_ranks = np.empty((len(book), 145), dtype=np.int64)
    for i in range(0, len(book), 512):
        block = book[i:i+512, all_moves].reshape(-1, n)
        all_ranks[i:i+512] = ranks(block).reshape(-1, 145)
    flat = all_ranks.ravel()
    flat.sort()
    if not (0 <= flat[0] and flat[-1] < factorial(n) and np.all(flat[1:] > flat[:-1])):
        raise ArithmeticError("overlapping or invalid balls")
    laws = {"center": len(book), "short_corrected": len(book) + 257 * 144,
            "all_corrected": flat.size}
    expected = [w.exact_p(n, corrected=False), w.exact_p(n, bits=8), w.exact_p(n, bits=16)]
    if [v / factorial(n) for v in laws.values()] != expected:
        raise ArithmeticError("incorrect event mass")
    chosen = list(range(257)) + np.random.default_rng(541049).choice(
        np.arange(257, len(book)), 32, replace=False
    ).tolist()
    checked = 0
    for label in chosen:
        value, bits = w._parse(label)
        original = w._code(n, label)
        for word in original[all_moves]:
            hit = w._read(word, .01, True)
            if not hit.detected or hit.value != value or hit.bits != bits:
                raise ArithmeticError("wrong at 1%")
            strict = w._read(word, .001, True)
            if strict.detected != (bits < 16 or np.array_equal(word, original)):
                raise ArithmeticError("wrong at 0.1%")
            checked += 1
    return dict(masses=laws, probabilities=expected, unique=True,
                sorted_ranks_sha256=hashlib.sha256(flat.astype("<i8", copy=False)).hexdigest(),
                dual_threshold_checks=checked)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("corpus", "cache"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    checks = exhaustive()
    print(checks, flush=True)
    items, _ = inputs(args.corpus, args.cache)
    items = {lang: arr.ravel().tolist() for lang, arr in items.items() if lang in ("en", "alt")}
    result = evaluate(items, None, specs=((13, 8), (13, 16)), ranks=("lexical",))
    out = dict(checks=checks, pilot=result)
    (HERE / "thirteen.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
