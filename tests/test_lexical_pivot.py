from bisect import bisect_right
from fractions import Fraction
from itertools import product
import math
import os
from pathlib import Path

import numpy as np
import pytest

from wassermark.lexical_pivot import (M, WEIGHTS, Edge, Lexicon, Reader, Table,
                                       dilution, group_value, level, sample_key)
from wassermark.pivot_sampling import Clocks, Projection, Writer, pools
from wassermark.word_tracks import cutoffs
from wassermark.wordcode import lexical_text


def test_integer_equivalence_including_endpoint():
    for start in cutoffs(3):
        for power in (1,4):
            assert level(start*M**(power-1),power,power)==bisect_right(cutoffs(3),start)
            assert level((start-1)*M**(power-1),power,power)==bisect_right(cutoffs(3),start-1)
    assert [dilution(WEIGHTS[k]) for k in ("H","E","W")]==[0,9,5]
    assert level(0,7,4)==0
    with pytest.raises(ValueError):
        level(M**4,7,4)


def test_pivot_unequal_powers_against_fractions():
    rng = np.random.default_rng(501001)
    for weights in WEIGHTS.values():
        for k in (1,2,5,10):
            fs = {("abc",(11,))}
            for i in range(k):
                fs.update({("abc",(11,71+i)),("abc",(11,71+i,901+i))})
            relevant = {e:weights[len(e[1])-1] for e in fs if len(e[1])<=len(weights)}
            for step in range(12):
                u = {e:int(rng.integers(M)) for e in sorted(fs)}
                u[("abc",(11,))] = M-1 if step%3==0 else u[("abc",(11,))]
                q = group_value(fs,u.__getitem__,weights)
                S = sum(relevant.values())
                # F^4 has integer exponents for all allowed weights.
                f4 = max(Fraction(u[e],M)**(4*S//w) for e,w in relevant.items())
                assert (1-Fraction(7,8)**q)**4 <= f4 < (1-Fraction(7,8)**(q+1))**4


def test_lexical_serialization_and_multisets():
    values = sample_key(bytes(32))
    features = [("a",(1,)),("ab",(1,)),("a",(1,2)),("a",(2,1)),("я",(1,2))]
    assert len(set(map(values,features)))==len(features)
    with pytest.raises(ValueError):
        sample_key(b"short")
    with pytest.raises(ValueError):
        values(("a",()))
    edges = [Edge(("a",1),(1,2,3)),Edge(("a",1),(1,2,4)),Edge(("a",1),(1,2,3))]
    t = Table([],edges,WEIGHTS["W"],values)
    assert t.n==1 and len(t.groups["a",1])==4
    assert t.changed([0])==(1,t.s)
    assert t.changed([0,2])==(1,Table([],edges[1:2],WEIGHTS["W"],values).s)
    assert t.changed([0,1,2])==(0,0)


def test_addition_never_dilutes_beyond_bound():
    feature = ("abc",(1,))
    other = {("abc",(1,2)),("abc",(1,2,3))}
    for weights in WEIGHTS.values():
        for x in (*cutoffs(3),M-1):
            values = {feature:x, **{k:0 for k in other}}
            before = group_value([feature],values.__getitem__,weights)
            after = group_value([feature,*other],values.__getitem__,weights)
            assert before-after<=dilution(weights)


def test_clock_reuse_and_background():
    a,b,c = (("a",(i,)) for i in [1,2,3])
    groups,mass = pools([a,a,b,None,c],[.1,.2,.3,.2,.2],{c})
    assert groups=={a:[0,1],b:[2],None:[3,4]} and mass==pytest.approx({a:.3,b:.3,None:.4})
    clock = Clocks(bytes(32),np.random.default_rng(1))
    clock.value = {a:M//2,b:M//4}.__getitem__
    assert clock.draw([a,b],[.6,.4])==0
    assert a in clock.retired and a not in clock.residual
    assert clock.residual[b]==pytest.approx(math.log(4)-2/3*math.log(2))
    clock.draw([a,None],[.6,.4])
    assert len(clock.residual)==1
    for bad in ([0.,0.],[-.1,1.1],[float("inf"),1.]):
        with pytest.raises(ValueError):
            clock.draw([a,b],bad)


def test_two_stage_joint_distribution():
    a,b,c = (("a",(i,)) for i in [1,2,3])
    rng = np.random.default_rng(501011)
    n = 12000
    counts = np.zeros((3,4))
    p = [.27,.43,.30]
    t = [[.1,.4,.25,.25],[.4,.15,.25,.2],[.1,.2,.2,.5]]
    for _ in range(n):
        clock = Clocks(rng.bytes(32),rng)
        j = clock.draw([a,b,None],p)
        k = clock.draw([b,c,b,a],t[j])
        counts[j,k] += 1
    expected = n*np.array(p)[:,None]*t
    assert np.max(np.abs(counts-expected)/np.sqrt(expected)) < 5


@pytest.fixture(scope="module")
def lexicon():
    name = os.environ.get("WM_TOKENIZER")
    if not name or not Path(name).exists():
        pytest.skip("Set WM_TOKENIZER to the pinned Qwen tokenizer")
    from wassermark.prose_generate import vocabulary
    return Lexicon(vocabulary(name))


def test_online_offline_alignment(lexicon):
    tok = lexicon.tok
    proj = Projection(tok)
    for text in ("Чай и чайник греются на вечерней плите!","один сон сон сон","fire water thermal decomposition",
                 "Привет, синхрофазотрон. Физико-технический факультет и необычный воздух."):
        ids = tok.encode(lexical_text(text),add_special_tokens=False).ids
        events = [proj.project(ids[:i],[token])[2][0] for i,token in enumerate(ids)]
        actual = set(e for e in events if e)
        expected = {e for edge in lexicon.edges(text)[1] for e in edge.features()}
        # An incomplete byte is ineligible online. Its corrected spelling may
        # only become visible on a later step. Check full equality on ASCII.
        if text.isascii():
            assert expected==actual
        else:
            assert actual <= expected
    w = Writer(tok,bytes(32),5)
    assert w.draw([151665],[1],[1.])==0 and w.off_prefix==1
    assert w.draw(None,[1],[1.])==0 and w.off_prefix==2


def test_one_arbitrary_lexical_edit(lexicon):
    def variants(tokens,probes):
        for split in range(len(tokens)+1):
            left,right = tokens[:split],tokens[split:]
            for t in probes:
                yield "insertion"," ".join(left+[t]+right)
                if right:
                    yield "substitution"," ".join(left+[t]+right[1:])
            if right:
                yield "deletion"," ".join(left+right[1:])
    base = ["a","леса","a","старых","a","старым","a","words","word","a"]
    trials = [base[:k] for k in (0,1,7,8)]
    trials.extend([list(t)+base[3:] for t in product(["яблоко","a","старый"],repeat=3)])
    rng = np.random.default_rng(501021)
    for mode in WEIGHTS:
        reader = Reader(lexicon,rng.bytes(32),mode=mode)
        for i,x in enumerate(trials):
            text = " ".join(x)
            proof = reader.certify(text)
            assert proof.clean==reader.detect(text)==reader.detect(text.upper().replace(" ","… 123, "))
            for edit,y in variants(x,["a","старые","я","miracle"]+(["транспонирование"*60] if i<6 else [])):
                assert reader.detect(y)<=getattr(proof,edit)<=proof.worst
