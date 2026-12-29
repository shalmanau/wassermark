"""Public synthetic checks of S17-R. No natural language or hidden keys."""
from collections import Counter
import json
from itertools import combinations, product
from math import comb, prod
from pathlib import Path
import platform
from random import Random
from time import perf_counter_ns

import numpy as np

from wassermark.entity_rs import EntityKey, Facts, SLOTS, candidates, encode


SEEDS = (617301, 617303, 617309)
ALPHA = 0.001


def key(rng: Random) -> EntityKey:
    return tuple(tuple(rng.sample(range(160), 160)) for _ in range(3))


def probability(m: tuple[int, ...], t: int, q: int = 160) -> float:
    # Independent counting by intersections with fixed pairs.
    def overlap_count(h: int, k: int) -> int:
        return comb(2, k) * comb(q - 2, h - k) if h >= k else 0

    count = sum(
        prod(overlap_count(h, k) for h, k in zip(m, ks))
        for ks in product(range(3), repeat=3) if sum(ks) >= t
    )
    return min(1.0, SLOTS * count / prod(comb(q, h) for h in m))


def direct(perms: EntityKey) -> np.ndarray:
    slots = np.arange(SLOTS)
    t = np.arange(6)
    coeff = (slots[:, None] // (79 ** np.arange(3))) % 79
    values = (coeff @ (t ** np.arange(3)[:, None])) % 79
    return np.asarray(perms)[t % 3, values + (t // 3) * 80]


def as_facts(items) -> Facts:
    by_type = [set() for _ in range(3)]
    for role, entity in items:
        by_type[role].add(int(entity))
    return tuple(map(frozenset, by_type))


def brute(bank: np.ndarray, facts: Facts) -> dict[int, int]:
    table = np.zeros((3, 160), dtype=bool)
    for i, ids in enumerate(facts):
        table[i, list(ids)] = True
    scores = table[np.arange(6) % 3, bank].sum(axis=1)
    return {int(i): int(scores[i]) for i in np.flatnonzero(scores >= 4)}


def verify_full(perms: EntityKey, bank: np.ndarray) -> dict:
    read_us = []
    for z, row in enumerate(bank.tolist()):
        a, b = encode(perms, z)
        if tuple(row) != a + b:
            raise AssertionError(("encoder mismatch", z))
        facts = tuple(map(frozenset, zip(a, b)))
        start = perf_counter_ns()
        scores = candidates(perms, facts)
        read_us.append((perf_counter_ns() - start) / 1000)
        if scores != {z: 6}:
            raise AssertionError(("reader mismatch", z))

    # Checking across all triples includes different stage assignments.
    # Position is recoverable from the role and permuted half. Distinct
    # position patterns give disjoint, typed signatures automatically.
    checked = 0
    for triple in combinations(range(6), 3):
        packed = bank[:, triple] @ np.array([160**2, 160, 1])
        if len(np.unique(packed)) != SLOTS:
            raise AssertionError(("shared signature", triple))
        checked += len(packed)
    return {
        "clean": SLOTS,
        "distinct_triples": checked,
        "reader_microseconds": dict(zip(
            ("median", "p95"), np.quantile(read_us, (.5, .95)).tolist()
        )),
    }


def operations(items: list[tuple[int, int]], rng: Random):
    def fresh(role):
        excluded = {e for t, e in items if t == role}
        return role, rng.choice(sorted(set(range(160)) - excluded))

    for i, j in combinations(range(6), 2):
        yield "erase2", [e for k, e in enumerate(items) if k not in (i, j)], 4
    for i, (role, _) in enumerate(items):
        rest = items[:i] + items[i + 1:]
        yield "erase1", rest, 5
        yield "replace_same", rest + [fresh(role)], 5
        yield "replace_cross", rest + [fresh((role + 1) % 3)], 5
        yield "add1", items + [fresh(role)], 6


def verify_edits(rng: Random, perms: EntityKey, bank: np.ndarray) -> dict:
    slots = [0, 1, 256, 257, SLOTS - 1] + rng.sample(range(258, SLOTS - 1), 19)
    counts, maxima = Counter(), Counter()
    for z in slots:
        items = [(i % 3, int(e)) for i, e in enumerate(bank[z])]
        for op, row, expected in operations(items, rng):
            facts = as_facts(row)
            found = candidates(perms, facts)
            best = max(found.values(), default=-1)
            winners = [s for s, score in found.items() if score == best]
            p = probability(tuple(map(len, facts)), best)
            if winners != [z] or best != expected or p > ALPHA:
                raise AssertionError((op, z, found, p))
            counts[op] += 1
            maxima[op] = max(p, maxima[op])
    return {"slots": len(slots), "correct": dict(counts), "max_p": dict(maxima)}


def verify_full_scan(rng: Random, perms: EntityKey, bank: np.ndarray) -> dict:
    checks, with_hits = 0, 0
    for n_words, extras in product((0, 1, 2), (0, 3, 12)):
        for _ in range(6):
            items = [
                (i % 3, e)
                for slot in rng.sample(range(SLOTS), n_words)
                for i, e in enumerate(bank[slot])
                if rng.random() < 0.85
            ]
            facts = as_facts(items + [(rng.randrange(3), rng.randrange(160)) for _ in range(extras)])
            found = candidates(perms, facts)
            if found != brute(bank, facts):
                raise AssertionError(("brute mismatch", facts))
            checks += 1
            with_hits += bool(found)
    return {"checked": checks, "with_hits": with_hits}


def run() -> dict:
    result = {"python": platform.python_version(), "alpha": ALPHA, "seeds": {}}
    for seed in SEEDS:
        rng = Random(seed)
        perms = key(rng)
        bank = direct(perms)
        if seed == SEEDS[0]:
            result["exhaustive"] = verify_full(perms, bank)
        result["seeds"][str(seed)] = {
            "edits": verify_edits(rng, perms, bank),
            "scan": verify_full_scan(rng, perms, bank),
        }
    result["minimum_q"] = next(q for q in range(4, 161)
                               if probability((1, 1, 2), 4, q) <= ALPHA)
    return result


if __name__ == "__main__":
    result = run()
    output = Path(__file__).with_name("rs_result.json")
    output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(output, result["exhaustive"])
