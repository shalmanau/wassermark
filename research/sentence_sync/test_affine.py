"""Independent, reduced direct check of S9c before using the three texts."""
from random import Random

import numpy as np
import pytest

from wassermark.word_payload import Pair, _indices
from .affine import Projection, compute
from .reader import Sync, perturbations

SEED = 541197


def test_projection():
    rng = Random(SEED)
    for count in range(1,10):
        for _ in range(30):
            q = rng.randrange(1,5)
            n = rng.randrange(1,6)
            a = [rng.randrange(1 << n) for _ in range(count)]
            c = [rng.randrange(1 << (q+2)) for _ in range(count)]
            target, shift = rng.randrange(1 << n), rng.randrange(1 << (q+2))
            relation = Projection(a,c,q)
            bad = np.zeros(1 << q,dtype=bool)
            relation.mark(target,shift,bad)
            exact = set()
            for u in range(1 << count):
                y, x = target, shift
                for j in _indices(u):
                    y ^= a[j]
                    x ^= c[j]
                if not y and (x >> q):
                    exact.add(x % (1 << q))
            assert set(np.flatnonzero(bad)) == exact


def example(options):
    rng = Random(SEED)
    r = Sync(rng.randbytes(38))

    def word():
        return "".join(rng.choices("abcdefghijklmnopqrstuv", k=6))

    return r, [[Pair(word(),word()) for _ in range(options)] + [Pair(".",".")] for _ in range(12)]


def ordinary(value, bits):
    if bits == 16:
        return value, bits
    return (value-1,8) if value else (None,0)


def independent(r, p, mask, value, bits):
    z = r.base.symbols(p.render(mask))
    for seq in perturbations(z):
        h = r.read(seq)
        if not h.detected or h.value != value or h.bits != bits:
            return False
    return True


@pytest.mark.parametrize("bits", [8,16])
def test_direct(bits):
    r, src = example(4)
    p = r.base.prepare(src)
    catalog = compute(r,src,bits)
    assert catalog.reachable.all()
    best, tries, cost = catalog.winners()
    states = [0,1,7,23,129,255,256] if bits == 8 else [*range(32),255,32768,65534,65535]
    tested = set()
    for i in states:
        mask = catalog.particular[i]
        value, width = ordinary(i,bits)
        assert p.solve(value,bits=width) == mask
        for j in (0, 1 + i % (len(catalog.flips)-1)):
            ok = independent(r,p,mask ^ catalog.flips[j],value,width)
            tested.add(ok)
            assert ok == catalog.ok[j,i]
        if i in (0,1,7,23,255,256,65535):
            check = r.certify(src,value,bits=width)
            if 0 < tries[i] <= 32:
                assert check.written is not None
                assert tries[i] == check.attempts and check.written.cost == cost[i]
                assert p.render(mask ^ catalog.flips[best[i]]) == check.written.text
            else:
                assert check.written is None
    if bits == 16:
        assert tested == {False,True}


def test_incomplete_rank():
    r, src = example(3)
    p = r.base.prepare(src)
    catalog = compute(r,src,16)
    assert p.rank(16) < r.base.long and not catalog.reachable.all()
    reachable = np.asarray([p.solve(i,bits=16) is not None for i in range(65536)])
    assert np.array_equal(reachable,catalog.reachable)
    assert 0 < reachable.sum() < 65536
    for i in np.flatnonzero(reachable)[:5]:
        mask = p.solve(int(i),bits=16)
        assert catalog.particular[i] == mask
        assert independent(r,p,mask,int(i),16) == catalog.ok[0,i]
    assert not catalog.ok[:,~reachable].any()
@pytest.mark.parametrize("bits", [8,16])
def test_mixed(bits):
    r, src = example(4)
    p = r.base.prepare(src)
    catalog = compute(r,src,bits,mixed=True)
    best, tries, cost = catalog.winners()
    for i in Random(541211).sample(range(len(tries)),20):
        value, width = ordinary(i,bits)
        check = r.certify(src,value,bits=width,mixed=True)
        if tries[i]:
            assert check.written is not None
            assert tries[i] == check.attempts and check.written.cost == cost[i]
            assert p.render(catalog.particular[i] ^ catalog.flips[best[i]]) == check.written.text
        else:
            assert check.written is None
