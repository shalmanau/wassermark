"""S72 alternative. Four cyclic books with equal conditional rival marginals.

The level statements use independent ideal uniform draws. Integer seeds are
for replay. No I/O, models, keys from other experiments or mutable state.
"""

from fractions import Fraction
from math import comb
from random import Random

N, R, M = 40, 6, 17
V = comb(N,R)
SHELL = tuple(comb(R,t)*comb(N-R,R-t) for t in range(R-2))
D = sum(SHELL)

# Each plan lives on two disjoint copies of Z/17. Six catalogue positions
# are unused before the final uniform relabeling of all 40 positions.
PATTERNS = (
    (84,  (0,1,2),     (0,1,3)),
    (76,  (0,1,2),     (0,1,4)),
    (297, (0,1,2),     (0,3,7)),
    (183, (0,1,2,4,7), (0,)),
)
TICKETS = sum(weight for weight,_,_ in PATTERNS)


def template(ticket: int) -> tuple[frozenset[int], ...]:
    """Before relabeling. Ticket is a zero-based uniform integer below 640."""
    if not 0 <= ticket < TICKETS:
        raise ValueError("Invalid book ticket")
    for weight, first, second in PATTERNS:
        if ticket < weight:
            return tuple(
                frozenset((x+d) % M for x in first)
                | frozenset(M+(x+d) % M for x in second)
                for d in range(M)
            )
        ticket -= weight
    raise AssertionError("inconsistent ticket count")


def book(seed: int) -> tuple[frozenset[int], ...]:
    """Replay the draw with one seed. Catalogue and message indices start at 0."""
    rng = Random(seed)
    rows = list(template(rng.randrange(TICKETS)))
    rng.shuffle(rows)
    labels = list(range(N))
    rng.shuffle(labels)
    return tuple(frozenset(labels[x] for x in row) for row in rows)


def rival_bound(count: int) -> Fraction:
    """Upper bound for >=1 rival among count eligible plans after revealing X.

    Eligibility must use no further book information given X and its number.
    Counting all public candidates instead of just eligible ones is conservative.
    """
    if count < 0:
        raise ValueError("Negative candidate count")
    return min(Fraction(1), Fraction(count*(M-1),D))
