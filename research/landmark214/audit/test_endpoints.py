from collections import Counter
from fractions import Fraction
from itertools import combinations, product
import json
from math import prod
from pathlib import Path
from random import Random

import numpy as np
import pytest

from research.mixtures212.algebra import parity, span
from .endpoints import (
    check_pool,
    edit_counts,
    envelope,
    forced_weights,
    misses,
    paired_bound,
    rank_bounds,
    upper,
)


def test_joint_rank_and_independent_unequal_probabilities():
    rng = Random(214212)
    for bits in (1, 2, 3):
        size = 1 << bits
        for _ in range(20):
            rows = [
                [
                    (rng.randrange(size), rng.randrange(size))
                    for _ in range(rng.randint(1, 3))
                ]
                for _ in range(rng.randint(1, 5))
            ]
            counts = np.full((size, size), len(rows) + 1)
            protected = counts.copy()
            ranks = []
            minima = [len(rows)] * (size - 1)
            weights = forced_weights(rows, bits)
            bound = paired_bound(weights, Fraction(1, 4))
            forced = misses(rows, bits)
            arbitrary = upper(forced, Fraction(1, 4))
            mandatory = [{x ^ y for x, y in row} for row in rows]
            mandatory = [row for row in mandatory if 0 not in row]
            for k, impossible in enumerate(forced, 1):
                assert impossible == sum(
                    all(parity(choices) for choices in product(*subset))
                    for subset in combinations(mandatory, k)
                )
            # Mask probabilities are mass[mask] / 4**n, with different
            # Bernoulli parameters in different positions.
            numerators = [(i % 3) + 1 for i in range(len(rows))]
            mass = {
                mask: prod(q if flip else 4 - q for q, flip in zip(numerators, mask))
                for mask in product((0, 1), repeat=len(rows))
            }
            for indexed in product(*(enumerate(row) for row in rows)):
                indices, selection = zip(*indexed)
                clean, full = map(parity, zip(*selection))
                edits = sum(j != 0 for j in indices)
                counts[clean, full] = min(counts[clean, full], edits)
                d = [x ^ y for x, y in selection]
                if sum(bool(u) for u in d) == len(mandatory):
                    protected[clean, full] = min(protected[clean, full], edits)
                ranks.append(len(span(d)))
                for a in range(1, size):
                    w = sum((a & v).bit_count() % 2 for v in d)
                    minima[a - 1] = min(w, minima[a - 1])
                totals = Counter()
                for mask, n in mass.items():
                    totals[parity(v for v, flip in zip(d, mask) if flip)] += n
                assert Fraction(max(totals.values()), 4 ** len(rows)) <= arbitrary
                if clean == full:
                    assert Fraction(totals[0], 4 ** len(rows)) <= bound
            assert np.array_equal(edit_counts(rows, bits), counts)
            assert np.array_equal(edit_counts(rows, bits, protect=True), protected)
            assert weights == minima
            assert (min(weights) > 0) == (min(ranks) == bits)
            lo, hi = rank_bounds(weights)
            assert lo <= min(ranks) <= hi


def test_projection_and_one_exceptional_character():
    rows = [[(0, 1)], [(0, 2)], [(0, 4), (0, 8)]]
    weights = forced_weights(rows, 3)
    assert weights.count(0) == 1
    assert rank_bounds(weights) == (2, 2)
    assert forced_weights(rows, 2) == weights[:3]
    assert edit_counts(rows, 2)[0, 3] == 0


def test_full_rank_without_any_forced_singletons():
    rows = [[(0, 1), (0, 3)], [(0, 2), (0, 3)], [(0, 1), (0, 2)]]
    assert forced_weights(rows, 2) == [1, 1, 1]
    assert paired_bound([1, 1, 1], Fraction(1, 2)) == Fraction(1, 4)


def test_clean_pool_must_check_interactions_between_distinct_options():
    doc = {
        "text": "Первая. Вторая. Третья.",
        "rows": [
            {"start": 0, "values": [{"text": "Первая.", "edit": None}]},
            {"start": 8, "values": [{"text": "Вторая.", "edit": None}]},
            {"start": 16, "values": [{"text": "Третья.", "edit": None}]},
        ],
    }
    doc["rows"][0]["values"].append(
        {"text": "«Начало.", "edit": {"start": 0, "end": 7, "text": "«Начало."}}
    )
    check_pool(doc)
    doc["rows"][2]["values"].append(
        {"text": "Конец.»", "edit": {"start": 16, "end": 23, "text": "Конец.»"}}
    )
    with pytest.raises(ValueError, match="cross-row lock"):
        check_pool(doc)


def test_whitespace_before_first_sentence():
    doc = {
        "text": "  Первая.",
        "rows": [{"start": 2, "values": [{"text": "Первая.", "edit": None}]}],
    }
    check_pool(doc)
    with pytest.raises(ValueError, match="prefix"):
        check_pool(dict(doc, text="А Первая."))


def test_published_intervals_and_s212_reference_without_local_model_data():
    here = Path(__file__).parent
    records = [
        json.loads(s) for s in (here / "endpoints.jsonl").read_text().splitlines()
    ]
    assert [r["index"] for r in records] == list(range(20))
    for r in records:
        assert r["pairs"] == r["protected_pairs"] == 65536
        assert r["equal_pairs"] == 256
        assert r["worst_protected_edits"] <= 10
        for b in (4, 8, 12, 16):
            expected = b - int(b == 16 and r["index"] == 2)
            assert r["rank_min_bounds"][str(b)] == [expected, expected]
    for name, lo, hi, part, total, best in (
        ("dev", "0.0163", "0.0166", records[:10], 80, 48),
        ("check", "0.0141", "0.0144", records[10:], 68, 39),
    ):
        assert envelope(part, Fraction(lo))["lower"] > 5
        assert envelope(part, Fraction(hi))["upper"] < 5
        path = here.parents[1] / "mixtures212" / f"{name}.json"
        baseline = json.loads(path.read_bytes())
        used = 0
        for item, r in zip(baseline, part, strict=True):
            assert item["index"] == r["index"]
            trial = item["voices"]["words"][1]
            assert trial["bits"] == 8
            result = trial["paired"]
            assert result["full"] and result["p"]["0.5"] == 1 / 256
            assert r["target_edits"] <= result["edits"]
            used += result["edits"]
        assert used == total
        assert sum(r["target_edits"] for r in part) == best
