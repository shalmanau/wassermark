from itertools import product
from random import Random
from research.mixtures212.algebra import parity
from research.mixtures212.probe import Variant, materialize
from .graph import Multi, separated
from .check import exact
from .live import prefetch


def test_dynamic_program():
    rng = Random(214)
    for _ in range(50):
        groups = [
            [
                Variant(j, rng.randrange(32), 0, rng.randrange(11))
                for j in range(rng.randint(1, 4))
            ]
            for i in range(rng.randint(1, 6))
        ]
        count, back = exact(groups, 5)
        reference = {}
        for path in product(*groups):
            m = parity(v.original for v in path)
            reference[m] = min(reference.get(m, 1000), sum(v.cost for v in path))
        assert count == len(reference)
        for k in range(32):
            found = back(k)
            assert bool(found) == (k in reference)
            if found:
                assert sum(v.cost for v in found) == reference[k]
                assert parity(v.original for v in found) == k


def test_empty_cache_orbit_and_split():
    from functools import lru_cache

    graph = {
        "Идёт снег.": "Снег идёт. Белый лес.",
        "Снег идёт.": "Снегопад.",
        "Снегопад.": "Снег идёт.",
        "Белый лес.": "Белый лес.",
    }
    f = lru_cache(None)(graph.__getitem__)
    prefetch(["Идёт снег."], f, 2, 9)
    assert f.cache_info().misses == 4
    reader = Multi(f, depth=9)
    assert reader.read("Идёт снег.") == reader.read("Белый лес. Снегопад.")
    assert f.cache_info().misses == 4


def test_leading_whitespace_and_line_breaks():
    doc = {
        "text": "  Раз.\n\nДва.  ",
        "rows": [
            {"start": 2, "values": [{"text": "Раз.", "after": "Пять."}]},
            {"start": 8, "values": [{"text": "Два.", "after": "Ноль."}]},
        ],
    }
    take = [Variant(0, 0, 0, 0)] * 2
    assert separated(doc, take)
    assert materialize(doc, take, 0) == doc["text"]
    assert materialize(doc, take, 1) == "  Пять.\n\nДва.  "
