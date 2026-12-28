"""One detector for present/absent marks, a bit, and an edited message."""
import numpy as np
import pytest

from wassermark.joint import (EDITOR, LEGACY, Evidence, JointReader, combine)
from wassermark.robust_words import ALPHA, EXACT, SIZE, RobustWords
from wassermark.wordcode import example, words
from wassermark.projected_race import ProjectedRace
from wassermark.local_race import LocalRace
from wassermark.live_mark import MarkError


class WordsAsIds:
    def encode(self,text,**_):
        from types import SimpleNamespace
        return SimpleNamespace(ids=[ord(w[0]) for w in words(text)])


def table():
    return {k:Evidence(1.,None,k) for k in ('editor','scan','scan_bit','local','local_bit','legacy','abs','abs_bit')}


def test_amount_charged_for_search():
    t=table()
    unknown=combine(t)
    assert unknown.p==1. and unknown.number is None
    t['local']=Evidence(.001,None,'local')
    assert combine(t).p==pytest.approx(.004/(1-EDITOR))
    assert combine(t,legacy=True).p==pytest.approx(.004/(1-EDITOR-LEGACY))
    t['editor']=Evidence(ALPHA,11,'robust_words')
    assert combine(t).rule=='robust_words'
    assert combine(t).number==11
    t['editor']=Evidence(EXACT,None,'robust_words')
    assert combine(t).p<.001


def construct():
    t=WordsAsIds()
    rng=np.random.default_rng(42)
    return JointReader(RobustWords(rng.bytes(32),int(rng.integers(SIZE))),
                       ProjectedRace(t,rng.bytes(32)),ProjectedRace(t,rng.bytes(32)),
                       LocalRace(t,rng.bytes(32)),LocalRace(t,rng.bytes(32)))


@pytest.mark.parametrize('number',[None,0,1,7,15])
def test_one_corrected_word_in_editors_example(number):
    j=construct()
    text,d=j.embed(example()[0],number)
    assert d['detected'] and d['number']==number
    body=words(text)
    for i in [0,len(body)//2,len(body)-1]:
        for replacement in [[],['ночью'],['ночью',body[i]]]:
            variant=body[:i]+replacement+body[i+1:]
            r=j.detect(' '.join(variant))
            assert r['detected'] and r['number']==number and r['rule']=='robust_words'
            assert r['p']<=.01


@pytest.mark.parametrize('value',[None,0,1])
def test_marker_identity_with_local_deletion(value):
    j=construct()
    new=j.reader(value)
    assert new is (j.local if value is None else j.local_binary)
    text=[]
    for i in range(32):
        a=new.address([ord(v) for v in text])
        pick=min if value==0 else max
        text.append(pick('abcdefghijklmnopqrstuvwxyz',key=lambda v:new.uniform(a,ord(v))))
    for trial in [text,text[:7]+text[8:],text[:4]+['zebra']+text[4:]]:
        d=j.detect(' '.join(trial))
        assert d['detected'] and d['number']==value
        assert d['rule']==('local' if value is None else 'local_bit')


def test_permanent_private_material(tmp_path):
    t=WordsAsIds()
    a=JointReader.load(t,tmp_path)
    b=JointReader.load(t,tmp_path)
    assert a.embed(example()[0],1)==b.embed(example()[0],1)
    assert len({c.key for c in [a.absolute,a.binary,a.local,a.local_binary]})==4
    with pytest.raises(MarkError):
        a.reader(True)
    with pytest.raises(MarkError):
        a.reader(2)
    assert not a.detect('one two three four five six seven')['detected']


def test_family_aware_writer_is_read_by_the_same_key_ring():
    j=construct()
    for model in ['ar','ar4','fast']:
        fast=model=='fast'
        for bit in (None,0,1):
            r=j.reader(bit,family=model)
            assert type(r) is (ProjectedRace if fast else LocalRace)
            text=[]
            for _ in range(32):
                a=r.address([ord(v) for v in text])
                pick=min if bit==0 else max
                text.append(pick('abcdefghijklmnopqrstuvwxyz',key=lambda v:r.uniform(a,ord(v))))
            for trial in [text,text[:7]+text[8:],text[:4]+['zebra']+text[4:]]:
                d=j.detect(' '.join(trial))
                assert d['detected'] and d['number']==bit
                assert d['rule_p']<=d['alpha']
    with pytest.raises(ValueError):
        j.reader(None,family='unknown')
