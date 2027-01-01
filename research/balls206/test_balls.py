"""Compare the quotient intersection with exhaustive binary choices."""

from random import Random

from wassermark.word_payload import BinaryBasis
from wassermark.meaning_select import _residual
from .packing import effects


def sums(cols):
    result = {0}
    for x in cols:
        result |= {v ^ x for v in result}
    return result


def test_span_and_quotient():
    rng = Random(206)
    for _ in range(256):
        real = [rng.randrange(256) for _ in range(rng.randrange(9))]
        groups = [
            [rng.randrange(256) for j in range(3)] for i in range(rng.randrange(1, 5))
        ]
        basis = BinaryBasis()
        for j, c in enumerate(real):
            basis.add(c, j)
        exact = {r ^ v for r in sums(real) for g in groups for v in sums(g)}
        possible = {v for v, _, _ in effects(basis, groups)}
        assert exact == {
            x for x in range(256) if _residual(basis.pivots, x)[0] in possible
        }
        assert len(exact) == len(possible) * (1 << basis.rank)
