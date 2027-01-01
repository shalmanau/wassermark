"""Small exact checks of summed binary rank and the local observation map."""

from random import Random

from .fit import Rank
from .observe import delta, cached


def test_rank_submodularity_and_rollback():
    rng = Random(201)
    for _ in range(100):
        a, b, c = [[rng.randrange(64) for j in range(3)] for i in range(3)]
        piv = Rank()
        assert 0 <= piv.add(0) == 0
        pivot_gain = piv.gain(a, True)
        assert not piv.gain(a, True)
        before = piv.pivots.copy()
        gain = piv.gain(c)
        assert gain == piv.gain(c)
        assert piv.pivots == before
        piv.gain(b, True)
        assert piv.gain(c) <= gain
        reachable = {0}
        for v in a:
            reachable |= {x ^ v for x in reachable}
        assert len(reachable) == 2**pivot_gain


def test_parity_and_insertions():
    def full(items):
        symbols = set()
        for l, r in zip(("", *items), (*items, "")):
            symbols.symmetric_difference_update(cached(l, r))
        return symbols

    a, b = "я", "вижу"
    for old in [("спектакль",), ("он", "он", "он"), ("в", "лесу")]:
        for new in [(), ("новое",), ("в", "селе"), old[::-1]]:
            assert (full((a, *old, b)) ^ full((a, *new, b))) == delta(a, old, b, new)
