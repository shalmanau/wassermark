from collections import Counter
import json
from itertools import combinations
from pathlib import Path
from random import Random

import pytest

from research.geo_fuzzy_opt import audit, edges, general, mixed

HERE = Path(general.__file__).parent


def test_equalizing_observations():
    expect = json.loads((HERE / "general.json").read_bytes())["small_cases"]
    for row in expect:
        assert row == general.elementary_check(row["q"], row["r"])


@pytest.mark.parametrize("bits", [8, 16])
def test_exact_component_moments(bits):
    expect = json.loads((HERE / "general.json").read_bytes())[str(bits)]
    got = general.check(bits)
    assert json.loads(json.dumps(got)) == expect


def test_fixed_component():
    expected = json.loads((HERE / "audit.json").read_bytes())
    assert json.loads(json.dumps(audit.check())) == expected
    assert len(set(edges.positions())) == 65536


@pytest.mark.parametrize("soft", [False, True])
def test_example_draw(soft):
    rows = mixed.sample(8, Random(641093), soft=soft)
    assert len(rows) == 256
    assert all(72 <= a < 532 and 72 <= b < 532 and
               532 <= x < 672 and 532 <= y < 672 for a, b, x, y in rows)
    pairs = Counter(tuple(sorted(pair)) for row in rows for pair in combinations(row, 2))
    assert len(pairs) == 6 * len(rows) and max(pairs.values()) == 1
