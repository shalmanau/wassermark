from collections import Counter
from itertools import combinations,product
from math import comb

import numpy as np
import pytest

from wassermark import cities as c
from wassermark import geo_fuzzy as f


def distance(word,other):
    row=list(range(len(other)+1))
    for k,t in enumerate(word,1):
        new=[k]
        for j,s in enumerate(other,1):
            new.append(min(row[j-1]+int(t!=s),new[-1]+1,row[j]+1))
        row=new
    return row[-1]


def test_distance():
    rng=np.random.default_rng(312514)
    for _ in range(500):
        a,b=[''.join(rng.choice(list("abcdef"),size=k)) for k in rng.integers(0,20,size=2)]
        assert f._distance(a,f.masks(a),b)==distance(a,b)
    for a,b in (("tutela","hutela"),("test","est"),("spelling","spraling"),("alphabet","lphaet")):
        assert f.deletion_keys(a)&f.deletion_keys(b)


@pytest.mark.parametrize("n,s",[(2,2),(4,6),(11,5)])
def test_weighted_volume(n,s):
    rng=np.random.default_rng(312517)
    for _ in range(10):
        first,second=[rng.choice([0,0,0,3,7,32],size=count).tolist() for count in (n,s)]
        hist=f.score_tail(n,s,list(filter(bool,first)),list(filter(bool,second)))
        permitted=Counter(sum(a+b) for a,b in product(combinations(first,2),combinations(second,2))
                          if sum(map(bool,a+b))>=3)
        assert hist[0]<=comb(n,2)*comb(s,2)
        for t,observed in enumerate(hist):
            assert observed==sum(k for z,k in permitted.items() if z>=t)


def test_modes():
    assert f.widths([1,4,670,700])==(0,)
    assert f.widths([4,670,700])==(0,1,2)
    assert f.widths([4,20,670,200])==(0,1,2)
    first,second=f.candidate_groups({k:32 for k in range(c.COUNT)},2)
    assert min(first)==672 and min(second)==3472 and len(first)==len(second)==24


def test_conservative_fallback():
    reader=c.CityReader(c.CityKey.demo(71907))
    for variant in ["base","hard","alias","weighted"]:
        h=f.FuzzyReader(reader,variant=variant)
        for b,v in ((0,None),(8,251),(16,64000)):
            text=reader.write(b,v)
            assert h.detect(text)==reader.detect(text)
            assert h.detect(text.upper())==h.detect(text)
        assert not h.detect("a b c").detected
        with pytest.raises(ValueError):
            h.detect("",alpha=1.2)


def test_weighted_matches_original_after_one_erasure_and_unique_names():
    for m in range(3):
        reader=c.CityReader(c.CityKey.demo(72175))
        truth=reader.encode(8*m,10 if m else None)
        for x in range(4):
            observed={idx:32 for i,idx in enumerate(truth) if i!=x}
            old=reader.read(observed)
            hits=list(f.options(reader,m,observed,1))
            assert len(hits)==1
            r=hits[0]
            assert (r.bits,r.value,r.p)==(old.bits,old.value,old.p)


def test_cases_and_unknown_variant():
    assert f.phonetic("шах")==f.phonetic("shakh")
    assert f.phonetic("philips")==f.phonetic("филипс")
    with pytest.raises(ValueError):
        f.FuzzyReader(c.CityReader(c.CityKey.demo(99)),variant="post_hoc")
