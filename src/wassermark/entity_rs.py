"""Indexed Reed–Solomon control for six typed entities, S17-R.

A score is only a candidate, not an accepted detection. The caller must apply
the joint threshold to the *original* cardinalities, including unused IDs.
No key or text is retained between calls.
"""

from itertools import combinations, product
from math import prod
from operator import index

EntityKey = tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]
Triplet = tuple[int, int, int]
Facts = tuple[frozenset[int], ...]
SLOTS = 1 + 256 + 65536
_FIELD = 79
_HALF = 80
_Q = 160
_POINTS = range(6)


def _coefficients(i: int, j: int, k: int) -> Triplet:
    """Lagrange basis at i, with zeroes j,k, in ascending degree."""
    c = pow((i - j) * (i - k), -1, _FIELD)
    return c * j * k % _FIELD, -c * (j + k) % _FIELD, c


_BASES = {
    (i, j, k): (_coefficients(i, j, k), _coefficients(j, i, k), _coefficients(k, i, j))
    for i, j, k in combinations(_POINTS, 3)
}


def _id(raw: int, size: int) -> int:
    try:
        n = index(raw)
    except TypeError as exc:
        raise ValueError("ID must be an integer") from exc
    if isinstance(raw, bool) or not 0 <= n < size:
        raise ValueError("ID outside its dictionary")
    return n


def _inverse(permutations: EntityKey) -> list[list[int]]:
    if len(permutations) != 3:
        raise ValueError("Three entity roles required")
    result = []
    for row in permutations:
        if len(row) != _Q:
            raise ValueError("Incorrect entity dictionary size")
        inverse = [-1] * _Q
        for internal, raw in enumerate(row):
            external = _id(raw, _Q)
            if inverse[external] != -1:
                raise ValueError("Repeated entity in a permutation")
            inverse[external] = internal
        result.append(inverse)
    return result


def _digits(slot: int) -> Triplet:
    top, a = divmod(slot, _FIELD)
    c, b = divmod(top, _FIELD)
    return a, b, c


def encode(permutations: EntityKey, slot: int) -> tuple[Triplet, Triplet]:
    """Return two (person, place, item) events in external dictionary IDs."""
    a, b, c = _digits(_id(slot, SLOTS))
    _inverse(permutations)  # Validate all rows, even unused positions.

    def lookup(t: int) -> int:
        x = (a + t * (b + t * c)) % _FIELD
        return index(permutations[t % 3][x + (t // 3) * _HALF])

    return (lookup(0), lookup(1), lookup(2)), (lookup(3), lookup(4), lookup(5))


def _proposals(ys: list[set[int]]) -> set[int] | range:
    # A full dictionary on input can induce millions of interpolation paths.
    # In that case scanning all slots still counts every hypothesis exactly.
    if sum(prod(len(ys[i]) for i in tri) for tri in _BASES) >= SLOTS:
        return range(SLOTS)
    slots = set()
    for (i, j, k), (u, v, w) in _BASES.items():
        if not (ys[i] and ys[j] and ys[k]):
            continue
        for x, y, z in product(ys[i], ys[j], ys[k]):
            c = (u[2] * x + v[2] * y + w[2] * z) % _FIELD
            if c > (SLOTS - 1) // (_FIELD**2):
                continue
            b = (u[1] * x + v[1] * y + w[1] * z) % _FIELD
            a = (u[0] * x + v[0] * y + w[0] * z) % _FIELD
            slot = a + _FIELD * (b + _FIELD * c)
            if slot < SLOTS:
                slots.add(slot)
    return slots


def candidates(permutations: EntityKey, facts: Facts) -> dict[int, int]:
    """Enumerate all slots sharing at least four distinct typed entities."""
    inverse = _inverse(permutations)
    if len(facts) != 3:
        raise ValueError("Three typed sets required")
    ys: list[set[int]] = [set() for _ in _POINTS]
    for role, values in enumerate(facts):
        for external in values:
            stage, value = divmod(inverse[role][_id(external, _Q)], _HALF)
            if value < _FIELD:
                ys[role + 3 * stage].add(value)
    if sum(map(bool, ys)) < 4:
        return {}

    hits = {}
    for slot in _proposals(ys):
        a, b, c = _digits(slot)
        score = sum((a + t * (b + t * c)) % _FIELD in ys[t] for t in _POINTS)
        if score >= 4:
            hits[slot] = score
    return hits
