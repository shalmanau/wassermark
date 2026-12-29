"""S22g/h against raw writer fields, exhaustive scores, and exact rational tails."""
from fractions import Fraction
import math
from types import SimpleNamespace

import numpy as np
import pytest

from research.conditional_payload.shortlist import (
    ShortlistReader, competitors, shortlist, uniform_matrix)
from wassermark.conditional_payload import ConditionalLaw, ConditionalReader, events, tables, weights
from wassermark.prose_generate import ProseWriter
from wassermark.prose_payload import ProsePayload
from wassermark.walsh_clock import B, PARITY, Q, WEIGHTS
from wassermark.walsh_local import cell


class Tiny:
    def encode(self,text,**kw):
        return SimpleNamespace(ids=[ord(t) for t in text])


TEXT = "Word word word word WORD word word word word, hello world!"


@pytest.mark.parametrize("bits",(8,16))
def test_exhaustive_integer_spectrum(bits):
    rng = np.random.default_rng(16+bits)
    integers = rng.integers(0,1<<64,17,dtype=np.uint64)
    rows = rng.integers(0,1<<bits,(17,B),dtype=np.uint16)
    rows[0],rows[1],rows[2] = 0,1,rows[3]
    messages = np.arange(1<<bits,dtype=np.uint16)
    for d in (0,2,4):
        law = ConditionalLaw(d)
        vals,hist = law.scores(integers,rows,bits)
        lo = ((integers>>(64-B-d))&((1<<d)-1)).astype(int)
        assert np.array_equal(hist,np.bincount(lo,minlength=1<<d))
        direct = np.zeros(len(messages),dtype=np.int64)
        for x,j,labels in zip(integers,lo,rows,strict=True):
            high = np.full(len(messages),int(x)>>(64-B),dtype=np.uint8)
            for k,label in enumerate(labels):
                high ^= PARITY[messages&label]<<k
            direct += law.w[j,high]
        assert np.array_equal(vals,direct)


@pytest.mark.parametrize("depth",(0,2,4))
def test_exact_integer_counts(depth):
    rng = np.random.default_rng(551+depth)
    law = ConditionalLaw(depth)
    for n in (1,5,10,12,23):
        idx = rng.integers(0,law.groups,n)
        hist = np.bincount(idx,minlength=law.groups)
        mass = np.array([1],dtype=object)
        for i in idx:
            mass = np.convolve(mass,np.bincount(law.w[i]).astype(object))
        tail = mass[::-1].cumsum()[::-1]
        for s in (0,1,10*n,16*n,20*n,28*n,len(tail)-1,len(tail)):
            truth = Fraction(tail[s] if s<len(tail) else 0,Q**n)
            lo,hi = law.bounds(hist,s)
            assert Fraction.from_float(lo)<=truth<=Fraction.from_float(hi)
            if n<=10:
                assert lo==hi
    assert law.bounds([0]*law.groups,1)==(0.,0.)
    with pytest.raises(ValueError):
        law.bounds([-1]*law.groups,1)
    with pytest.raises(ValueError):
        law.bounds([],1)


def test_depth_zero_legacy_and_reader_edges():
    assert np.array_equal(weights(0)[0],WEIGHTS)
    with pytest.raises(ValueError):
        weights(5)
    reader = ConditionalReader(Tiny(),bytes(32),law=ConditionalLaw(0))
    assert not reader.detect("abc").detected
    standard = reader.prose.candidates(TEXT)
    new = reader.candidates(TEXT)
    for b in standard:
        a,c = standard[b],new[b]
        assert (a.guess,a.tied,a.units)==(c.guess,c.tied,c.units)
        assert a.p==pytest.approx(c.p,abs=1.e-10)
    assert reader.candidates(TEXT.replace("word","  WORD !!! "))==new
    assert reader.detect(TEXT)==reader.prose.detect(TEXT)
    with pytest.raises(ValueError):
        ShortlistReader(Tiny(),bytes(32),k=3,mode="rank")


@pytest.mark.parametrize("bits",(8,16))
def test_writer_midpoints_and_aggregate_clocks(bits):
    key = bytes(32)
    base = ProsePayload(Tiny(),key)
    field = base.encoders[bits]
    _,sites,codes = events(base,TEXT)
    selected = np.array([0,(1<<bits)-1,37,42],dtype=np.uint16)
    raw,labels = tables(field,codes)
    u = uniform_matrix(raw,labels,selected)
    h = [{1:.3,2:.7} for _ in sites]
    h[0] = {}
    a = competitors(field,sites,h,selected)
    assert np.isnan(a[:,0]).all()
    for j,m in enumerate(selected):
        writer = ProseWriter(Tiny(),key,bits=bits,value=int(m))
        for i,(address,token) in enumerate(sites):
            assert u[j,i]==writer.uniform(address,token)
            if i:
                clock = min(-math.log(writer.uniform(address,k))/v for k,v in h[i].items())
                assert a[j,i]==pytest.approx(clock)
        for d in (0,2,4):
            law = ConditionalLaw(d)
            sums,_ = law.scores(raw,labels,bits)
            quantized = np.floor(u[j]*Q*(1<<d)).astype(int)
            assert sums[m]==sum(law.w[x%(1<<d),x>>d] for x in quantized)


@pytest.mark.parametrize("k",(1,4))
def test_shortlists_and_repeatable_predictions(k):
    vals = np.array([1,1,2,2,2,2,4,0,9])
    assert sorted(shortlist(vals,k).tolist())==([8] if k==1 else [2,3,6,8])
    h = [{1:.3,2:.7} for _ in TEXT]
    for mode in ("full","redraw","rank","shrink"):
        reader = ShortlistReader(Tiny(),bytes(32),k=k,mode=mode)
        if mode in ("rank","shrink"):
            with pytest.raises(ValueError):
                reader.detect(TEXT)
        count = len(reader.prose.local.ids(TEXT))
        a = reader.detect(TEXT,alternatives=h[:count])
        b = reader.detect(TEXT.lower(),alternatives=h[:count])
        assert a==b
        assert not reader.detect("abc").detected


def test_conditional_counterexample():
    from research.conditional_payload.counterexample import lower_bound
    bound=lower_bound()
    assert bound["p"]==Fraction(1295705,32**8)
    assert bound["wrong_direct"]>Fraction(9113,10000)
    assert bound["wrong_conditional"]>Fraction(9598,10000)
    assert bound["joint"]<Fraction(48,100000)
