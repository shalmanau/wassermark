"""S30 grammar code, including exact public outputs and unmarked controls."""
from itertools import combinations
from math import perm

import numpy as np
import pytest

from wassermark import grammar_example as ge


def test_every_lexeme_roundtrips_in_both_languages():
    assert len(ge._load()[1])==5152
    for i in range(ge.Q):
        row=tuple((i+7*j)%ge.Q for j in range(6))
        for lang in ("en","ru"):
            for extra in (False,True):
                text=ge.render(row,lang,explain=extra).upper()
                assert ge.extract(text)==tuple(frozenset((v,)) for v in row)


@pytest.mark.parametrize("data",[None,b"\x00",b"\xff",b"\0\0",b"\0\1",b"\xff\xff"])
def test_correctable_edits_and_repetition(data):
    reader=ge.Exercise(ge.GrammarKey.demo(21))
    options=reader.proposals(data,rng=np.random.default_rng(45))
    assert len(options)==3
    assert all(len(set(col))==3 for col in zip(*options,strict=True))
    for row in options:
        hit=reader.detect(ge.render(row,"ru"))
        assert hit.detected and hit.data==data and hit.bits==8*len(data or b"")
    row=options[0]
    observed=tuple(frozenset((v,)) for v in row)
    for j in range(6):
        x=list(observed)
        x[j]=frozenset()
        hit=reader.read(x)
        assert hit.detected and hit.data==data
        for a in range(6):
            y=x.copy()
            y[a]=y[a]|{(row[a]+1)%ge.Q}
            hit=reader.read(y)
            assert hit.detected and hit.data==data
            assert not reader.read(y,exact=True).detected
            assert not reader.read(y,alpha=hit.p/2).detected
    for u,v in combinations(range(6),2):
        erased=list(observed)
        erased[u]=erased[v]=frozenset()
        assert not reader.read(erased,alpha=.001).detected
        hit=reader.read(erased,alpha=.01)
        assert hit.detected and hit.data==data


def test_no_guess_outside_claims():
    reader=ge.Exercise(ge.GrammarKey.demo(111))
    assert not reader.detect("").detected
    assert not reader.detect("Her example has no slots.").detected
    assert ge.profile((1,1,1,1,2,2))==(0,1)
    for invalid in [b"",b"123",1,2.0]:
        with pytest.raises(ValueError):
            reader.proposals(invalid)
    for d in [None,b"\0",b"\0\0",b"\xff\xff"]:
        assert ge.unpack(ge.message(d))==d
