"""S19d. Independent comparison to the full arbitrary-graph search."""
from fractions import Fraction

import numpy as np
import pytest

from wassermark.relation_payload import _Matching,_volumes,render
from wassermark.relation_picnic import (
    JointGame,_partial,public_search,render_picnic,soft_cost,
)


@pytest.mark.parametrize("n",(8,10))
def test_partial_polynomials(n):
    for k in range(n+1):
        col = frozenset((i,n-1-i) for i in range(k))
        assert dict(_partial(n,k))==_Matching(n,col).prices


def compare(text,game,alpha):
    p = public_search(text,alpha)
    assert p.cost==soft_cost(text,alpha)
    assert Fraction.from_float(p.cost)>=Fraction(p.numerator,p.denominator)
    assert p.cost<=alpha
    actual = p.decode(game)
    assert actual==game.decode(text,alpha=alpha,soft=True)
    if actual.detected:
        assert actual.p<=p.cost
    if p.animals:
        volumes = _volumes([_Matching(p.animals,col) for col in p.graph])
        expected = max(((k,v) for k,v in volumes.items() if v<=p.cap),default=(None,0))
        assert (p.radius,p.volume)==expected


def changed(a,*spec):
    b = [list(c) for c in a]
    for j,k in spec:
        b[j][:k] = b[j][1:k]+b[j][:1]
    return tuple(tuple(col) for col in b)


@pytest.mark.parametrize("n",(8,10))
@pytest.mark.parametrize("alpha",(.001,.01))
def test_public_search(n,alpha):
    game = JointGame(619341)
    clean = game.assignment(b"\x00\x00A",animals=n)
    rng = np.random.default_rng([n,619342])
    specs = [(),((0,2),),((0,2),(1,2)),((1,3),),((2,4),)]
    variants = [changed(clean,*spec) for spec in specs]
    variants.extend(tuple(tuple(map(int,rng.permutation(n))) for _ in clean) for _ in range(2))
    for j,x in enumerate(variants):
        text = (render if j%2 else render_picnic)(x)
        compare(text,game,alpha)
    text = render_picnic(clean)
    for partial in (text.replace("fox","animal"),text.replace("fox","bear")):
        compare(partial,game,alpha)


def test_none_and_small_budget():
    game = JointGame(10)
    compare("There are no relations here.",game,.001)
    compare("The fox plays the flute. The wolf has a bottle.",game,.001)
    compare("The fox plays the flute.",game,.001)
    compare(game.encode("b"),game,1e-10)
    with pytest.raises(ValueError):
        public_search("missing",float("nan"))
