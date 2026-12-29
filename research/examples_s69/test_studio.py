from collections import Counter
import json
from pathlib import Path
import random

import numpy as np
import pytest

from . import answer, code, geo_answer, typed
from .studio import CHEMISTRY, GEOGRAPHY, PROFILES, Examples, _index, MAX_CHARS


HERE=Path(__file__).parent


def test_separated_and_public_auto():
    for path,mode,collisions in [("outputs.json",CHEMISTRY,{(21,):1}),
                                 ("geo_outputs.json",GEOGRAPHY,{(87,):6,(32,):1}),
                                 ("confirm_outputs.json",GEOGRAPHY,{(87,):1,(32,):1})]:
        counter=Counter()
        other=GEOGRAPHY if mode==CHEMISTRY else CHEMISTRY
        for row in json.loads((HERE/path).read_text()):
            demo=Examples(row["seed"])
            text=row["source"]
            assert demo.matches(text)
            planner=Examples.plan(text)
            assert planner.profile==mode and planner.price<=.001
            assert demo.plan(text,other) is None
            parser=answer if other==CHEMISTRY else geo_answer
            # Diagnostic failed on homonyms. A single ID cannot route the other task.
            if ids:=parser.extract(text):
                counter[tuple(sorted(ids))]+=1
            got=demo.detect(text)
            assert got==demo.detect(text,profile=mode)
            assert got.raw.hex()==row["raw"]
            assert not got.missing and not got.extra
            assert got.text==text
            output=demo.create(mode,got.raw,row["lang"])
            assert output.text==text.replace("“","").replace("”","")
            assert demo.detect(text,profile=other) is None
            for channel,judge in row["checks"].items():
                obs=row[channel]
                prediction=demo.detect(obs)
                assert prediction==demo.detect(obs,profile=mode)
                assert bool(prediction and prediction.raw==got.raw)==judge["correct"]
                assert bool(prediction and prediction.raw!=got.raw)==judge["wrong"]
        assert counter==collisions


def test_mixed_rejected_before_key(monkeypatch):
    x=Examples(222,geography_seed=65)
    a=x.create(CHEMISTRY,b"\x00","ru")
    b=x.create(GEOGRAPHY,b"hu","en")
    text=a.text+"\n"+b.text
    assert x.detect(text,profile=CHEMISTRY).raw==b"\x00"
    assert x.detect(text,profile=GEOGRAPHY).raw==b"hu"
    def fail(_):
        pytest.fail("A key was consulted before a public refusal")
    monkeypatch.setattr(x,"_book",fail)
    assert not x.matches(text) and x.detect(text) is None
    assert x.detect(a.text,alpha=0) is None
    assert x.detect("Просто текст без подходящего набора имён.") is None


@pytest.mark.parametrize("profile",PROFILES)
def test_one_error_with_extra_name(profile):
    labels=answer.EN if profile==CHEMISTRY else geo_answer.LABELS["en"]
    sc=Examples(123,geography_seed=456)
    for value in (None,b"\0",b"\0\0",b"\xff\xff",b"hu","я".encode()):
        original=sc.create(profile,value,"en")
        ids=sorted(sc.plan(original.text).values)
        lost=ids[0]
        other=min(set(labels)-set(ids))
        reduced=" ".join(labels[i] for i in reversed(ids[1:]))
        for edited,missing,extra in ((reduced,True,False),
                                     (reduced+" "+labels[other],True,True),
                                     (original.text+" "+labels[other],False,True)):
            got=sc.detect(edited)
            assert got.raw==value and got.profile==profile
            assert bool(got.extra)==extra and bool(got.missing)==missing
            if missing:
                assert got.missing.en==labels[lost]
            if extra:
                assert got.extra.en==labels[other]
        foreign="Paris" if profile==CHEMISTRY else "hydrogen"
        assert sc.detect(reduced+" "+foreign).raw==value


@pytest.mark.parametrize("profile",PROFILES)
def test_clipping(profile):
    # Compare every suffix count against the unclipped table.
    short=_index(profile)
    if profile==CHEMISTRY:
        base=code.Index()
        left,right=base.lo,short.lo
    else:
        base=typed.Index()
        left,right=base.table,short.table
    assert not right.flags.writeable
    for a,b in zip(left,right,strict=True):
        assert np.all(np.minimum(a,65535)==b)
    rng=random.Random(69950)
    for k,m in code.SHORT.items():
        for rank in [0,m-1,*rng.sample(range(m),20)]:
            x=base.unrank(k,rank)
            assert x==short.unrank(k,rank) and short.rank(x)==rank
        for rank in (m,m+1,base.total(k)-1):
            assert short.rank(base.unrank(k,rank))>=m
    assert _index(profile) is short


def test_invalid_arguments():
    studio=Examples(132)
    for raw in (b"",b"123",0,"hu"):
        with pytest.raises(ValueError):
            studio.create(GEOGRAPHY,raw)
    for args in (("x",None), (CHEMISTRY,b"hu","de")):
        with pytest.raises(ValueError):
            studio.create(*args)
    assert studio.detect("a"*(MAX_CHARS+1)) is None
    with pytest.raises(ValueError):
        studio.detect("text",alpha=float("nan"))


def test_homonyms_do_not_route_one_word_edits():
    # Test the fixed words and all independently variable words, including
    # every genitive generated in a full neighbouring pair.
    shared={w for w in answer.KEYS if geo_answer.extract(w)}
    assert shared=={"германия","германии","германию","франция","франции","францию"}
    for i in range(59):
        for k in (6,8):
            # One full pair and k-2 distinct singles, alternating sides.
            ids=frozenset([2*i+1,2*i+2]+[
                2*((i+j+1)%59)+1+j%2 for j in range(k-2)])
            for home,other in ((answer,geo_answer),(geo_answer,answer)):
                for lang in ("ru","en"):
                    text=home.render(ids,lang)
                    assert home.extract(text)==ids
                    assert len(other.extract(text))<=2
                    assert not other.extract(text)-other.extract("Франция Германия")
