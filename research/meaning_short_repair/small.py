"""Diagnostic fixed alphabets on small banks. Not part of either deployed protocol."""
from __future__ import annotations

import argparse
from bisect import bisect_right
from collections import defaultdict
import csv
from fractions import Fraction
from itertools import product
from pathlib import Path

from .bounds import leftover
from .sources import KEYS, sources
from .verify import attacks
from wassermark import meaning_short_compat as compat
from wassermark import meaning_short_repair as short
from wassermark import meaning_text as old
from wassermark.meaning_frame import _EN, _RU
from wassermark.word_payload import _indices

ALPHABETS = {"h": tuple(_EN+_RU),
             "hu": tuple("".join(pair) for a in (_EN, _RU) for pair in product(a, repeat=2))}
SCHEMES = ("q2", "q3", "q4", "q5", "q6", "mix2", "mix3", "mix4", "mix5")
LEVELS = ("strict", "alone", "weak")


def profile(p, key, scheme):
    prof = short._Profile(p, key, scheme)
    prof.offset = old._digest(key+b"/s104-study", b"shift"+p.n.to_bytes(4, "little"))
    return prof


def guard(spec, count, level):
    alpha = {"strict": leftover(spec.n), "alone": Fraction(1, 2048), "weak": Fraction(1, 128)}[level]
    if not alpha:
        return None
    scale = spec.volume*count*alpha.denominator
    width = ((scale-1)//alpha.numerator).bit_length()
    data = (count-1).bit_length()
    g = max(spec.labels, width-data)
    assert Fraction(spec.volume*count, 1 << (data+g)) <= alpha
    return g


def read(text, key, scheme, names, g):
    prof = profile(old._pieces(text), key, scheme)
    value, _ = prof._repair(prof.value())
    if value is None or value & ((1 << g)-1):
        return None
    mark = (value >> g) & ((1 << (len(names)-1).bit_length())-1)
    return names[mark] if mark < len(names) else None


def union(current, variants):
    """Minimum price and edit mask for each XOR sum of two disjoint parts."""
    joined = {}
    for a, (cost, mask) in current.items():
        for b, (other, more) in variants.items():
            state = cost+other, mask | more
            if (a ^ b) not in joined or state < joined[a ^ b]:
                joined[a ^ b] = state
    return joined


def partitions(p, cols):
    groups = defaultdict(list)
    for i, c in enumerate(cols):
        groups[p.groups[c.start]].append((i, c))
    states = []
    for group in groups.values():
        ends, rows = [], [{0: (0, 0)}]
        for i, c in sorted(group, key=lambda x: x[1].end):
            row = rows[-1].copy()
            for value, (cost, mask) in rows[bisect_right(ends, c.start)].items():
                candidate = cost+c.cost, mask | (1 << i)
                if (value ^ c.delta) not in row or candidate < row[value ^ c.delta]:
                    row[value ^ c.delta] = candidate
            rows.append(row)
            ends.append(c.end)
        assert len(rows[-1]) <= 64
        states.append(rows[-1])
    left, right = {0: (0, 0)}, {0: (0, 0)}
    for group in sorted(states, key=len, reverse=True):
        if len(left) > len(right):
            left, right = right, left
        left = union(left, group)
        if max(len(left), len(right)) > 300_000:
            raise ValueError("outside the pre-specified small-lattice study")
    return left, right


def solutions(halves, value, g, alphabet):
    guard_mask = (1 << g)-1
    symbol_mask = (1 << (len(alphabet)-1).bit_length())-1
    left, right = halves
    table = defaultdict(list)
    for a, state in left.items():
        table[(a ^ value) & guard_mask].append((a ^ value, state))
    result = defaultdict(list)
    for b, (other, more) in right.items():
        for x, (cost, mask) in table.get(b & guard_mask, ()):
            index = ((b ^ x) >> g) & symbol_mask
            if index < len(alphabet):
                result[alphabet[index]].append((cost+other, mask | more))
    return result


def compare(doc, k, key, scheme):
    p = old._pieces(doc.text)
    prof = profile(p, key, scheme)
    options, variants = old._options(p, prof, doc.edits, old.WIDTH)
    halves = partitions(p, options)
    value = prof.value()
    old_errors = None
    for target, alphabet in ALPHABETS.items():
        for level in LEVELS:
            g = guard(prof.spec, len(alphabet), level)
            if g is None:
                continue
            result = solutions(halves, value, g, alphabet)
            record = dict(family=doc.family, doc=doc.label, n=p.n, key=k, scheme=scheme, message=target,
                          level=level, width=g+(len(alphabet)-1).bit_length(), available=len(result),
                          alphabet=len(alphabet), candidates=len(result[target]), success=0, price="",
                          selected="", checks=0, ambiguous=0)
            for price, mask in sorted(result[target]):
                chosen = [variants[i] for i in _indices(mask)]
                marked = old.apply(doc.text, chosen)
                assert read(marked, key, scheme, alphabet, g) == target
                if level != "alone":
                    parsed = old._pieces(marked)
                    legacy = old._Profile(parsed, True, key)
                    if old_errors is None:
                        old_errors = compat._errors(legacy)
                    if not compat._certified(legacy, old_errors, target):
                        continue
                    compact = old._Profile(parsed, False, key).read()
                    if compact and compact.message != target:
                        continue
                record.update(success=1, price=round(price, 4),
                              selected=" ".join(str(doc.edits.index(e)) for e in chosen))
                for _, broken in attacks(marked):
                    assert read(broken, key, scheme, alphabet, g) == target
                    if level != "alone":
                        prev = old.decode(broken, key=key)
                        if prev and prev.message != target:
                            assert not prev.protected
                            record["ambiguous"] += 1
                    record["checks"] += 1
                break
            yield record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with args.output.open("w", newline="") as stream:
        writer = None
        for doc in sources(args.root, ("bank3", "s89", "s108")):
            if old._pieces(doc.text).n >= 64:
                continue
            rows = [r for i, key in enumerate(KEYS) for name in SCHEMES for r in compare(doc, i, key, name)]
            if writer is None:
                writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
                writer.writeheader()
            writer.writerows(rows)
            stream.flush()
            print(doc.family, doc.label, [(level, target, sum(t["success"] for t in rows if
                  t["level"] == level and t["message"] == target)) for level in LEVELS for target in ALPHABETS],
                  flush=True)


if __name__ == "__main__":
    main()
