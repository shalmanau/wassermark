"""Independent index and direct-enumeration checks for B4."""
import numpy as np
import pytest

from research.word_address import reader
from wassermark.exp_scan import contributions, detect
from wassermark.projected_race import ProjectedRace


STARTS = {5, 6, 7}


@pytest.mark.parametrize('previous', [False, True])
def test_one_address_per_cell(previous):
    ids = [2, 1, 1, 5, 6, 3, 5, 1, 5, 1, 1, 1, 1, 7]
    n = 6
    t = reader.tape(ids, STARTS, n, previous)
    assert [reader.next_address(ids[:i], STARTS, v, previous)
            for i, v in enumerate(ids)] == [x for x, _ in t.base]
    for k in range(n+1):
        up = t.base[:t.bounds[k]] + t.plus[t.bounds[k]-int(previous):]
        assert len(up) == len(set(a for a, _ in up)) == len(ids)
        if k < n:
            down = t.base[:t.bounds[k]] + t.minus[t.bounds[k+1]-t.bounds[1]:]
            assert len(down) == len(set(a for a, _ in down))
            assert len(down) == len(ids) - np.diff(t.bounds)[k]


@pytest.mark.parametrize('previous', [False, True])
def test_literal_enumeration(previous):
    rng = np.random.default_rng(59123)
    for _ in range(50):
        ids = rng.integers(1, 8, size=17).tolist()
        n = 1+sum(v in STARTS for v in ids[1:])
        if n == 1:
            continue
        t = reader.tape(ids, STARTS, n, previous)
        all_cells = sorted(set(t.base + t.plus + t.minus))
        lookup = dict(zip(all_cells, rng.exponential(size=len(all_cells)), strict=True))
        def field(cells):
            return np.array([lookup[x] for x in cells])
        def brute(cut, inserted):
            value = 0.
            for (w, j), token in t.base:
                if inserted and w == cut:
                    continue
                addr = w - int(w > cut) if inserted else w + int(w >= cut)
                value += lookup[((addr, j), token)]
            return value
        exact = [max(brute(k, flag) for k in range(n+1-int(flag))) for flag in [False, True]]
        actual = reader.peaks(t, field(t.base), field(t.plus), field(t.minus))
        np.testing.assert_allclose(actual, exact, rtol=1e-14)


def test_one_replacement_locality():
    before = [2, 1, 1, 6, 1, 1, 5, 6, 7, 7, 7, 7, 7]
    after = before[:3]+[7]+before[6:]
    for previous in [False, True]:
        x, y = [reader.tape(v, STARTS, 9, previous).base for v in [before, after]]
        assert x[:3] == y[:3]
        assert x[6+int(previous):] == y[4+int(previous):]
        assert (x[6] != y[4]) == previous


def test_position_control():
    ids = [2, 3, 1, 1, 7, 3, 4, 4, 1, 7, 8, 1, 1]
    text = 'a b c d e f g h'
    race = ProjectedRace(None, b"0"*32)
    race.ids = lambda _: ids
    results = detect(race, text)
    x, y = reader.position_scores(ids, lambda cells:
                                  contributions([race.uniform(i, v) for i, v in cells]))
    assert reader.decision(x, 8)[1] == pytest.approx(results.p_abs)
    assert reader.decision(y, 8)[1] == pytest.approx(results.p)
    assert reader.decision(y, 7) == (None, 1.0)
