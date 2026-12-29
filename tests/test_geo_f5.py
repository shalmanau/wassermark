"""Finite expectations for the general set bound after one public disclosure."""
from collections import Counter
from fractions import Fraction
from itertools import permutations
from math import comb

import pytest

from research.geo_fuzzy import f5,f5proof
from wassermark import cities as c


def test_singleton_bound_is_attained():
    rows=((0,1,6,7),(2,3,8,9),(0,2,10,11),(1,4,8,10),(3,4,6,11),(4,5,7,9))
    n=s=6
    weights=f5.coefficients(n,s,rows)
    assert weights.ordinary==Fraction(len(rows),comb(6,2)**2)
    per_word=[]
    for true in rows:
        counts=Counter()
        n_free=sorted(set(range(6))-set(true))
        s_free=sorted(set(range(6,12))-set(true))
        draws=0
        for north in permutations(n_free):
            for south in permutations(s_free):
                image=dict(zip(n_free+s_free,north+south,strict=True))
                for row in rows:
                    if row!=true:
                        counts[frozenset(image.get(v,v) for v in row)]+=1
                draws+=1
        assert sum(counts.values())==draws*(len(rows)-1)
        assert all(len(set(true)&other)<=1 for other in counts)
        # Competitor events for a singleton are mutually exclusive.
        per_word.append(Fraction(max(counts.values()),draws))
    assert max(per_word)==weights.exposed


def test_sharp_factors_and_profile_contract():
    expected=[0,247,65048]
    for j in (0,1,2):
        price=f5.unit(j)
        assert max(price.factors)==f5proof.lower(j)==expected[j]
        assert price.joint<=price.ordinary*Fraction(102,100)
    assert len(f5.code(2)[2])==17


def test_all_refined_pairs_distinct():
    for mode in range(3):
        data,links,_=f5.code(mode)
        pairs=set()
        for row in data:
            for i,a in enumerate(row):
                for b in row[i+1:]:
                    k=min(a,b)*c.COUNT+max(a,b)
                    assert k not in pairs
                    pairs.add(k)
        assert len(pairs)==len(data)*6
        assert sum(map(len,links))==4*len(data)


def test_one_name_replacement_and_conflicts():
    reader=f5.Reader(c.CityKey.demo(635001))
    for width,value in ((0,None),(8,231),(16,2026)):
        places=reader.encode(width,value)
        text=reader.write(width,value)
        altered=text
        for i in places[:1]:
            word=c.vocabulary()[0][i]["names"][2]
            j=next(z for z in range(c.COUNT) if c.mode_of(z)==width//8 and z not in places)
            altered=altered.replace(word,c.vocabulary()[0][j]["names"][2],1)
        for t in (text,altered):
            q=reader.detect(t)
            assert q.detected and (q.bits,q.value)==(width,value) and q.p<=.001
            assert reader.detect(t,alpha=.01)==q
        hits=[candidate for menu in f5.menus(text) for candidate in reader.candidates(menu)]
        assert len(hits)==1
        assert f5.decide(hits*2,.001).reason=="ambiguous"
    assert not reader.detect("No recognizable names here.").detected
    with pytest.raises(ValueError):
        reader.detect("Text",alpha=.02)


def test_published_replay_completion_and_spelling_prices():
    from research.geo_fuzzy import f5audit
    _,outputs=f5audit.newer.load(f5audit.newer.HERE)
    rows=f5audit.newer.cases()
    for i in (65,69,85):
        menu=f5.menus(outputs[i]["text"])
        for seed in f5audit.SEEDS:
            reader=f5audit.conditioned(seed,1,rows[i//2])
            choices=[z for t in menu for z in reader.candidates(t)]
            result=reader.detect(outputs[i]["text"],alpha=.01)
            assert result.detected and result.value==rows[i//2]["num"]
            assert result==f5.decide(choices,.01)
            assert result.p>=f5.decide(choices,.01,joint=False).p


def test_F6_and_F5mix_orbits():
    from research.geo_fuzzy.mix_check import lower,card,incidence
    from research.geo_fuzzy_opt.mixed import soft_goal
    for bits,params,target in ((8,(460,140,256),Fraction(255,745798)),
                               (16,(2800,660,65536),Fraction(196605,304455284))):
        n,s,m=params
        assert lower(*params)==target
        best=Fraction(m-1,sum(card(n-2,s-2)))
        assert best==soft_goal(bits)[2]<Fraction(m,comb(n,2)*comb(s,2))
        assert not any(incidence(n,s,2,2,2,2))
