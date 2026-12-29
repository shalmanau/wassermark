"""One real word edit, two erasures, nested prices and visible-role ambiguity."""
from itertools import combinations, permutations
from math import prod

import numpy as np
import pytest

from wassermark import grammar_verb as gv

MODES=("transfer","diverse")
SAMPLE=(None,b"\x00",b"\x00\x00",b"\xff",b"\xff\xff")


def mk(mode):
    return gv.Exercise(gv.Key.demo(12345),mode=mode)


def test_verbs():
    assert gv._lookup() and gv.V==len(gv.ACTIONS)
    for i,(*forms,aliases) in enumerate(gv.ACTIONS):
        for word in forms+aliases.split():
            assert gv.extract(word)==(frozenset(),)*6+(frozenset({i}),)
    # "spotted" already encodes a physical property in S30.
    assert gv.extract("spotted")[3] and not gv.extract("spotted")[6]


@pytest.mark.parametrize("mode",MODES)
@pytest.mark.parametrize("data",SAMPLE)
def test_guarantees(mode,data):
    r=mk(mode)
    m=gv.ge.message(data)
    for t in (0,gv._size(m,r.sizes)-1):
        ids=r.word(m,t)
        ref=[{x} for x in ids]
        def ok(obs,alpha=.001):
            answer=r.read(obs,alpha=alpha)
            assert answer.detected and answer.data==data and 0<answer.p<=alpha
            return answer.p
        ok(ref)
        for lang in ("en","ru"):
            obs=gv.extract(gv.render(ids,lang))
            assert list(obs)==ref
        for j,q in enumerate(gv.CAPACITY):
            a=ref.copy()
            a[j]=set()
            ok(a)
            for x in range(q):
                b=ref.copy()
                b[j]={x}
                ok(b)
                b[j]|=ref[j]
                ok(b)
        for j,k in permutations(range(7),2):
            a=ref.copy()
            a[j]=set()
            a[k]=ref[k]|{(ids[k]+1)%gv.CAPACITY[k]}
            ok(a)
        for j,k in combinations(range(7),2):
            a=ref.copy()
            a[j]=a[k]=set()
            p=ok(a,.01)
            if mode=="diverse" and t==0:
                assert p<.001


@pytest.mark.parametrize("mode",MODES)
def test_matching_and_control(mode):
    r=mk(mode)
    for k in range(50):
        for data in SAMPLE:
            options=r.proposals(data,rng=np.random.default_rng(k))
            assert all(len(set(col))==3 for col in zip(*options,strict=True))
            assert (None if gv.best(options) is None else gv.best(options)[:-1])==(
                gv.ge.best([z[:-1] for z in options]))
    assert not r.detect("Nothing here.").detected
    with pytest.raises(ValueError):
        r.detect("",alpha=1.)


def test_transfer_nested_verification():
    r=mk("transfer")
    w=r.word(65000,1)
    a=[{x} for x in w]
    a[1]=set()
    a[4]=set()
    assert r.read(a).detected
    a[6]={(w[6]+1)%gv.V}
    assert not r.read(a).detected and r.read(a,alpha=.01).detected
    a[6].add(w[6])
    assert not r.read(a).detected and r.read(a,alpha=.01).detected


def test_diverse_one_edit_and_two_loss_cost():
    R=65*257+39*65536
    den=prod(gv.CAPACITY)
    assert gv.profile((1,)*7,mode="diverse")==(
        R*(13+6*66),den)
    for i,j in permutations(range(7),2):
        counts=[1]*7
        counts[i]=0
        counts[j]=2
        a,b=gv.profile(counts,mode="diverse")
        assert (a,b)==(2*R,den//gv.CAPACITY[i])
        assert a*1000<b
        counts[j]=0
        u,v=gv.profile(counts,mode="diverse",preferred=True)
        a,b=gv.profile(counts,mode="diverse")
        assert b==v==den//gv.CAPACITY[i]//gv.CAPACITY[j]
        assert u*1000<v and a*100<b
