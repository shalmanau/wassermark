from bisect import bisect_right
from fractions import Fraction
from itertools import product
from math import comb
import os
from pathlib import Path
import numpy as np
import pytest
from wassermark.word_tracks import M,TrackReader,tail,cutoffs
from wassermark.word_track_race import TrackRace
from wassermark.local_race import LocalRace
from wassermark.word_heads import HeadReader


@pytest.fixture(scope="module")
def race():
    name=os.environ.get("WM_TOKENIZER")
    if not name or not Path(name).exists():
        pytest.skip("Set WM_TOKENIZER to the pinned public vocabulary")
    from wassermark.prose_generate import vocabulary
    return TrackRace(vocabulary(name),np.random.default_rng([8,2751]).bytes(32))


def test_integer_grid():
    for scale in (1,3):
        q=2**scale-1
        table=cutoffs(scale)
        for z,lo in enumerate(table,1):
            assert M-lo==M*q**z//(q+1)**z
            assert bisect_right(table,lo)>=z and bisect_right(table,lo-1)<z
        z=len(table)+1
        assert M*q**z//(q+1)**z==0
        for n in range(1,20):
            for s in range(80):
                N=n+s-1
                expected=Fraction(sum(comb(N,i)*q**(N-i) for i in range(n)),(1+q)**N)
                assert Fraction(tail(n,s,scale))>=expected and tail(n,s,scale)-float(expected)<=2e-16


def test_incremental_and_batch_address(race):
    old=HeadReader(LocalRace(race.tok,race.key))
    track=TrackReader(race,mode="first1",scale=1)
    for text in ("","Дом","Мы составляем школьную задачу про дом на горе и мой город",
                 "AbC elonGate long,long over over over–одинаково и забор гуляет",
                 "А мы тут с тобой в два ведра черпали воду и мы ели сыр"):
        ids=race.ids(text)
        addresses=race.addresses(ids)
        assert [race.address(ids[:i]) for i in range(len(ids))]==addresses
        assert len(set(addresses))==len(ids)
        assert race.matches(ids,dict(zip(addresses,ids,strict=True)))==len(ids)
        assert old.certify(text)==track.certify(text)
        reader=TrackReader(race)
        _,rows=reader.rows(text)
        visible=set(zip(addresses,ids,strict=True))
        for r in rows:
            assert r.size<=3
            assert all(((r.head,r.k,d),v) in visible for d,v in enumerate(r.inside))
            assert r.target is None or ((r.head,r.k,r.edge),r.target) in visible


@pytest.mark.parametrize("mode",["rim3","rim1","first1","first3"])
def test_certify(race,mode):
    reader=TrackReader(race,mode=mode)
    base=['a','английские','an','a','word','a','word','the','a']
    panel=[base[:i] for i in (0,1,7,8,9)]
    panel+=[list(t)+base[3:] for t in product(['я','a','ананас','the'],repeat=3)]
    long=['переподписывание'*13,'earthquake'*20]
    n=0
    for i,x in enumerate(panel):
        text=" ".join(x)
        bound=reader.certify(text)
        assert reader.detect(text)==bound.clean
        for j in range(len(x)+1):
            for w in ['a','earth','земля','the','из','английский']+(long if i<9 else []):
                t=" ".join(x[:j]+[w]+x[j:])
                assert reader.detect(t)<=bound.insertion,(i,t,bound)
                n+=1
                if j<len(x):
                    t=" ".join(x[:j]+[w]+x[j+1:])
                    assert reader.detect(t)<=bound.substitution,(i,t,bound)
                    n+=1
            if j<len(x):
                t=" ".join(x[:j]+x[j+1:])
                assert reader.detect(t)<=bound.deletion,(i,t,bound)
                n+=1
    assert n>8000
    for token in ('длинно'*2048,'token'*4096):
        cert=reader.certify(' '.join(base))
        assert reader.detect(' '.join(base[:2]+[token]+base[2:]))<=cert.insertion


def test_protect_legacy_readers(race):
    from wassermark.local_certificate import LocalCertificate
    for reader in (HeadReader,LocalCertificate):
        with pytest.raises(ValueError):
            reader(race)
