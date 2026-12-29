from functools import reduce
from itertools import product
from operator import xor

import numpy as np
import pytest

from research.auto_rewrite.channel import Reader
from research.auto_rewrite.drafts import spans
from research.auto_rewrite.judge import BIT
from research.auto_rewrite.search import Choice,Grid,Half,solve,partition
from research.auto_rewrite.moments import moments
from research.auto_rewrite.verify import cartesian,holes,supports
from wassermark.sentence_bytes import SentenceBytes,_low_rank

KEY = np.random.default_rng(42).bytes(44)
TEXT = "These words form a complete sentence. "*10


def test_finite_reference():
    assert len(cartesian())==192
    assert len(holes())==2
    assert supports()[6]["count"]==21
    for d in (10,15,20):
        exact = moments((32,32,32,32),d)
        assert exact["lower"]==exact["upper"]==1


@pytest.mark.parametrize("alpha",[.01,.001])
def test_rank(alpha):
    r = Reader(KEY,alpha)
    for n in range(1,33):
        if r.active(n):
            matrix = r.tables(n)
            rank = _low_rank(y[1<<b] for b in range(5) for y in matrix)
            assert rank==max(r.active(n).values())
        assert 0<=r.fee(n)<=alpha
    assert not r.decode("").detected
    assert not r.decode("No.").detected
    assert not r.decode(TEXT*4).detected


def test_null_exact():
    r = Reader(KEY,.001)
    assert r.active(4)=={0:19}
    assert sum(r.correct(o,4).detected for o in range(1<<19))==125
    assert r.fee(4)==125/(1<<19)


@pytest.mark.parametrize("bits",BIT)
@pytest.mark.parametrize("word_xor",[True,False])
def test_roundtrip(bits,word_xor):
    r = Reader(KEY,word_xor=word_xor)
    n = 10
    seq = r.symbols(TEXT)
    target0 = reduce(xor,(row[z] for row,z in zip(r.tables(n),seq,strict=True)))
    for v in ([0,(1<<bits)-1] if bits else [None]):
        target,d = r.center(n,v,bits)
        offset = (r.offset ^ target ^ target0) & ((1<<d)-1)
        p = Reader(KEY[:32]+offset.to_bytes(12,"little"),word_xor=word_xor)
        assert p.decode(TEXT).value==v and p.decode(TEXT).bits==bits
        for i in range(n):
            for z in range(32):
                hit = p.read(seq[:i]+(z,)+seq[i+1:])
                assert hit.detected and hit.bits==bits and hit.value==v
        assert p.decode(TEXT.replace("These words","Different words",1)).detected
    with pytest.raises(ValueError):
        r.center(5,0,0)
    with pytest.raises(ValueError):
        r.center(10,16,4)


def test_half_solver():
    rng = np.random.default_rng(29)
    for _ in range(80):
        groups = [[(int(rng.integers(32)),Choice("",0,0 if not j else int(rng.integers(50))))
                   for j in range(int(rng.integers(1,5)))] for _i in range(5)]
        sides,counts = partition(groups,limit=10)
        groups = [g[:c] for g,c in zip(groups,counts)]
        a,b = [Half(i,groups) for i in sides]
        assert max(len(a.s),len(b.s))<=10
        for target in range(8):
            got = solve(a,b,target,3)
            optimum = min((sum(c.cost for _,c in x) for x in product(*groups)
                           if reduce(xor,(h for h,_ in x))&7==target),default=None)
            assert (None if got is None else got[2])==optimum


@pytest.mark.parametrize("r",[Reader(KEY),SentenceBytes(KEY),SentenceBytes(KEY,symbol_bits=5)])
def test_grid(r):
    row = dict(text=TEXT,slots=spans(TEXT))
    opts = [[Choice(s["body"],0,0)]+[Choice(s["body"]+" "+c,1,j+1)
             for j,c in enumerate("abcdef")] for s in row["slots"]]
    grid = Grid(r,row,opts,limit=1000)
    for b in (0,8,16):
        value = 0 if b else None
        grid.write(value,b)
    # Force the exact zero-message center by changing only the offset.
    t,d = grid.center(0,8)
    obs = reduce(xor,(g[0][0] for g in grid.groups))
    offset = int.from_bytes(KEY[32:],"little")^t^obs
    key = KEY[:32]+offset.to_bytes(12,"little")
    other = Reader(key) if isinstance(r,Reader) else SentenceBytes(key,symbol_bits=r.s)
    written = Grid(other,row,opts,limit=1000).write(0,8)
    assert written.text==TEXT and written.cost==0
