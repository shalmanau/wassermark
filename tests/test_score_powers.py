"""Exact dyadic reference laws and conservative cutoff tests for S18."""
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pytest

from wassermark.score_powers import PowerLaw
from wassermark.walsh_clock import WEIGHTS,ScoreLaw


def inside(lo,hi,numerator,q):
    # Compare as integers, never by rounding an exact fraction to float64.
    a,b = lo.as_integer_ratio()
    c,d = hi.as_integer_ratio()
    return a*q<=numerator*b and numerator*d<=c*q


def check_exact(weights,counts):
    law = PowerLaw(weights)
    kernel = np.bincount(weights).astype(object)
    pmf = np.array([1],dtype=object)
    checked = 0
    for n in range(max(counts)+1):
        if n in counts:
            reverse = pmf[::-1].cumsum()[::-1]
            assert reverse[0]==32**n
            prev = 1.
            for score,t in enumerate(reverse):
                lo,hi = law.bounds(n,score)
                assert 0.<=lo<=hi<=1.
                assert inside(lo,hi,int(t),1<<(5*n)), (n,score,lo,hi)
                assert hi<=prev+2.e-15
                prev = hi
                checked += 1
            assert law.sf(n,len(pmf))==0. and law.sf(n,-1)==1.
        if n<max(counts):
            pmf = np.convolve(pmf,kernel)
    return checked


def test_exact_weights():
    counts = [*range(17),24,31,32,63,64]
    actual = check_exact(WEIGHTS,counts)
    assert actual==sum(n*int(WEIGHTS.max())+1 for n in counts)


@pytest.mark.parametrize('weights',[
    np.ones(32,dtype=int)*4,
    np.array([0]*31+[15]),
    np.array([1,4,8,15]*8),
    np.random.default_rng(1337).integers(18,size=32)])
def test_exact_alphabets(weights):
    check_exact(weights,[0,1,2,7,10,12,23])


def test_boundaries_and_original_decisions():
    old,law = ScoreLaw(),PowerLaw(WEIGHTS)
    for n in (0,1,8,12,24,80,128):
        for a in (.01,.001,.01/(256*3),.001/(65536*12)):
            s = law.critical(n,a)
            assert law.sf(n,s)<=a<law.bounds(n,s-1)[0]
            assert old.sf(n,s)<=a<old.sf(n,s-1)
    assert PowerLaw(np.array([2,4]*16)).critical(1,.5)==3
    assert law.critical(21,0.)==21*int(WEIGHTS.max())+1
    with pytest.raises(ValueError):
        law.sf(-1,5)
    with pytest.raises(TypeError):
        law.sf(5,2.1)
    with pytest.raises(ValueError):
        law.critical(5,1.)
    with pytest.raises(ValueError):
        PowerLaw(np.ones(31,dtype=int))
    with pytest.raises(ValueError):
        PowerLaw(-np.ones(32,dtype=int))


def test_cache_no_cache_and_threaded_consistency():
    law = PowerLaw(WEIGHTS,max_cache_bytes=2048)
    uncached = PowerLaw(WEIGHTS,max_cache_bytes=0)
    cases = [(n,n*19) for n in [55,53,70,30,18,55,18,16,24,25]]
    with ThreadPoolExecutor(max_workers=2) as pool:
        observed = list(pool.map(lambda p:law.bounds(*p),cases))
    assert observed==[uncached.bounds(n,s) for n,s in cases]
    assert uncached.cache_info()['bytes']==0
    assert 0<=law.cache_info()['bytes']<=2048
    law.clear()
    assert law.cache_info()['bytes']==0


def test_long_text_cutoff():
    law = PowerLaw(WEIGHTS)
    n = 4097
    a = .001/(3*65536)
    s = law.critical(n,a)
    assert law.sf(n,s)<=a<law.bounds(n,s-1)[0]
    assert law.cache_info()['bytes']<2**24


def test_reader_option_and_original_fallback():
    from types import SimpleNamespace
    from wassermark.combined import CombinedKey,CombinedReader
    from wassermark.walsh_clock import decide

    class Letters:
        def encode(self,text,**kwargs):
            return SimpleNamespace(ids=[ord(t) for t in text])

    k = CombinedKey.demo(3643)
    old = CombinedReader(Letters(),k)
    new = CombinedReader(Letters(),k,fast_scores=True)
    assert old.prose.score_law is None and isinstance(new.prose.score_law,PowerLaw)
    for text in ('','some words','One two three four five six seven eight.',
                 'Пробный русский текст из восьми слов для проверки.'):
        a,b = old.evaluate(text),new.evaluate(text)
        assert a.prose.p==pytest.approx(b.prose.p,abs=1.e-9)
        for level in (.01,.001):
            x,y = a.decide(level),b.decide(level)
            assert (x.detected,x.bits,x.value,x.channels)==(y.detected,y.bits,y.value,y.channels)
    assert new.prose.score_law.cache_info()['rows']>0
    args = dict(units=12,types=12,count_words=11,single=True)
    v = np.arange(12)
    assert decide(v,**args)==decide(v,score_law=object(),**args)
