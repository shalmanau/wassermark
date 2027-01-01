"""Check all endpoint pairs and the worst-case rank over the S212 word pool."""

import argparse
from fractions import Fraction
from itertools import combinations
import json
from pathlib import Path
from random import Random

import numpy as np

from research.mixtures212.voices import entries, value
from wassermark.meaning_editor import _LOCKED, sentences
from wassermark.meaning_text import Edit


def check_pool(doc):
    """Verify the clean segmentation for *all* choices before using local F.

    Check every earlier/later pair on each line directly with the parser's
    lock regex, independently of S214's reverse scan. A first cross-row
    match also crosses when the intervening rows are removed.
    """
    offset = doc["rows"][0]["start"] if doc["rows"] else 0
    if not 0 <= offset <= len(doc["text"]) or doc["text"][:offset].strip():
        raise ValueError("Invalid source prefix")
    earlier = []
    for row, (items, gap, last) in zip(doc["rows"], entries(doc), strict=True):
        source = items[0]["text"]
        end = offset + len(source)
        if (
            row["start"] != offset
            or doc["text"][offset:end] != source
            or items[0]["edit"] is not None
            or gap.strip()
            or (not last and not gap)
        ):
            raise ValueError("Invalid source partition")
        for j, item in enumerate(items):
            s = item["text"]
            if j:
                e = Edit(**item["edit"])
                if not offset <= e.start < e.end <= end or s != (
                    doc["text"][offset : e.start] + e.text + doc["text"][e.end : end]
                ):
                    raise ValueError("Edit does not reconstruct its own row")
            suffix = [] if last else ["Продолжение."]
            parts = [t for _, t in sentences(s + gap + "".join(suffix))]
            if parts != [s, *suffix]:
                raise ValueError("Changed sentence boundary")
            for old in earlier:
                if any(
                    m.start() < len(old) < m.end()
                    for m in _LOCKED.finditer(old + " " + s)
                ):
                    raise ValueError("Possible cross-row lock")
        if "\r" in gap or "\n" in gap:
            earlier = []
        else:
            earlier.extend(v["text"] for v in items)
        offset = end + len(gap)
    if offset != len(doc["text"]):
        raise ValueError("Incomplete source partition")


def edit_counts(rows, bits, *, protect=False):
    """Minimum edited rows per (clean, full) pair. len(rows)+1 means unreachable."""
    if not 1 <= bits <= 8:
        raise ValueError("Pair table supports 1 to 8 bits per endpoint")
    n = 1 << bits
    indices = np.arange(n * n, dtype=np.int32)
    states = np.full(n * n, len(rows) + 1, dtype=np.int32)
    states[0] = 0
    for row in rows:
        step = np.full_like(states, len(rows) + 1)
        require_zero = protect and any(x % n == y % n for x, y in row)
        for j, (clean, full) in enumerate(row):
            if require_zero and clean % n != full % n:
                continue
            pair = ((clean % n) << bits) | (full % n)
            np.minimum(step, states[indices ^ pair] + (j != 0), out=step)
        states = step
    return states.reshape(n, n)


def forced_weights(rows, bits):
    """Least possible weight for each nonzero character, over all choices."""
    if not 1 <= bits <= 16:
        raise ValueError("Character table supports 1 to 16 bits")
    n = 1 << bits
    a = np.arange(n, dtype=np.int32)
    odd = np.fromiter((i.bit_count() % 2 for i in range(n)), dtype=bool, count=n)
    weights = np.zeros(n, dtype=np.int32)
    for row in rows:
        deltas = {(c ^ f) % n for c, f in row}
        if not deltas:
            raise ValueError("Each row needs at least one choice")
        if 0 not in deltas:
            forced = np.ones(n, dtype=bool)
            for d in deltas:
                forced &= odd[a & d]
            weights += forced
    return weights[1:].tolist()


def rank_bounds(weights):
    """Bounds on the minimum rank, with no specified payload."""
    n = len(weights) + 1
    bits = n.bit_length() - 1
    if n != 1 << bits:
        raise ValueError("Need one weight per nonzero character")
    z = weights.count(0)
    return bits - ((z + 1).bit_length() - 1), bits - int(z > 0)


def paired_bound(weights, p):
    """Upper bound when both endpoints agree and each p_i is in [p,1-p]."""
    if not 0 <= p <= Fraction(1, 2):
        raise ValueError("Need 0 <= p <= 1/2")
    q = 1 - 2 * p
    return (1 + sum(q ** (w + w % 2) for w in weights)) / (1 + len(weights))


def misses(rows, bits):
    """Count masks of sizes 1..4 that always miss zero on compulsory rows."""
    if not 1 <= bits <= 8:
        raise ValueError("Support masks are for 1 to 8 bits")
    deltas = [{(x ^ y) % (1 << bits) for x, y in row} for row in rows]
    required = [d for d in deltas if 0 not in d]
    ids = range(len(required))
    # Bit d denotes that this singleton or pair can contribute d.
    singles = [sum(1 << d for d in row) for row in required]
    pairs = {
        (i, j): sum(1 << d for d in {x ^ y for x in required[i] for y in required[j]})
        for i, j in combinations(ids, 2)
    }
    return (
        len(required),
        sum(not (s & 1) for s in pairs.values()),
        sum(not (pairs[i, j] & singles[k]) for i, j, k in combinations(ids, 3)),
        sum(not (pairs[i, j] & pairs[k, h]) for i, j, k, h in combinations(ids, 4)),
    )


def upper(counts, p):
    """Any target, independent flip probabilities between p and 1-p."""
    if not 0 <= p <= Fraction(1, 2):
        raise ValueError("Need 0 <= p <= 1/2")
    m = counts[0]
    return 1 - sum(
        count * p**j * (1 - p) ** (m - j) for j, count in enumerate(counts, 1) if count
    )


def report(doc):
    check_pool(doc)
    rows = [
        [(value(v["text"], "words"), value(v["after"], "words")) for v in items]
        for items, _, _ in entries(doc)
    ]
    costs = edit_counts(rows, 8)
    protected = edit_counts(rows, 8, protect=True)
    target = Random(212000 + int(doc["id"])).getrandbits(8)
    reachable = costs <= len(rows)
    weights = forced_weights(rows, 16)
    profiles = {b: weights[: (1 << b) - 1] for b in (4, 8, 12, 16)}

    def finite(x):
        return int(x) if x <= len(rows) else None

    return dict(
        index=doc["index"],
        sentences=len(rows),
        pairs=int(reachable.sum()),
        equal_pairs=int(reachable.trace()),
        worst_pair_edits=finite(costs.max()),
        worst_equal_edits=finite(costs.diagonal().max()),
        target_edits=finite(costs[target, target]),
        protected_pairs=int((protected <= len(rows)).sum()),
        worst_protected_edits=finite(protected.max()),
        misses=misses(rows, 8),
        min_forced={b: min(w) for b, w in profiles.items()},
        zeros={b: w.count(0) for b, w in profiles.items()},
        rank_min_bounds={b: rank_bounds(w) for b, w in profiles.items()},
        paired_upper_p25=float(paired_bound(profiles[8], Fraction(1, 4))),
    )


def envelope(records, p):
    """Bounds on the best expected count for independent common p."""
    bound = sum(upper(r["misses"], p) for r in records)
    attainable = sum(
        (1 - p) ** r["misses"][0] for r in records if r["protected_pairs"] == 65536
    )
    return dict(p=float(p), lower=float(attainable), upper=float(bound))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("articles", type=Path, nargs="+")
    parser.add_argument("--p", action="append", type=Fraction, default=[])
    args = parser.parse_args()
    records = []
    for path in args.articles:
        records.append(report(json.loads(path.read_bytes())))
        print(json.dumps(records[-1]))
    for p in args.p:
        print(json.dumps(envelope(records, p)))
