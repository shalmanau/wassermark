from fractions import Fraction
from itertools import product
from math import comb
import os
from pathlib import Path
import numpy as np
import pytest
from wassermark.word_heads import HeadReader,Head,upper
from wassermark.local_race import LocalRace
from wassermark.wordcode import words


def test_exact_tail_against_integer_formula():
    for n in range(1,28):
        for s in range(0,51):
            target=Fraction(sum(comb(n+s-1,i) for i in range(n)),1<<(n+s-1))
            p=upper(n,s)
            assert Fraction(p)>=target
            assert p-float(target)<=2e-16
    assert upper(0,0)==1.


def test_score_boundaries():
    class Fake:
        def uniform(self,address,value):
            return ((1<<52)-(1<<(52-value))+.5)*2.**-52
    fake=HeadReader.__new__(HeadReader)
    fake.race=Fake()
    assert [fake.z(Head(3,0,v,True)) for v in range(53)]==list(range(53))


@pytest.fixture(scope="module")
def reader():
    name=os.environ.get("WM_TOKENIZER")
    if not name or not Path(name).exists():
        pytest.skip("set WM_TOKENIZER to the pinned public vocabulary")
    from wassermark.prose_generate import vocabulary
    tok=vocabulary(name)
    return HeadReader(LocalRace(tok,np.random.default_rng([8,2751]).bytes(32)))


def test_same_address_as_original(reader):
    for text in ("я", "", "ТЫ три трубы на чердаке три тройка", "and red and a and a вот потом again",
                 "Много много много длинных слов в одном предложении без повторов"):
        count,rows=reader.rows(text)
        assert count==len(words(text))
        ids=reader.race.ids(text)
        visible=set(zip(reader.race.addresses(ids),ids,strict=True))
        assert all(((h.token,h.count),h.next) in visible for h in rows if h.next is not None)


def variants(x,probes):
    for j in range(len(x)+1):
        for t in probes:
            yield 'insertion'," ".join(x[:j]+[t]+x[j:])
            if j<len(x):
                yield 'substitution'," ".join(x[:j]+[t]+x[j+1:])
        if j<len(x):
            yield 'deletion'," ".join(x[:j]+x[j+1:])


def test_certified_including_arbitrary_word_sizes(reader):
    base=['a','английские','an','a','word','a','word','the','a']
    panel=[base[:i] for i in (0,1,7,8,9)]
    panel+= [list(t)+base[3:] for t in product(['я','a','ананас','the'],repeat=3)]
    long=['переподписывание'*13,'earthquake'*20]
    n=0
    for i,x in enumerate(panel):
        text=" ".join(x)
        bound=reader.certify(text)
        assert reader.detect(text)==bound.clean
        for action,t in variants(x,['a','earth','земля','the','из','английский']+(long if i<9 else [])):
            assert reader.detect(t)<=getattr(bound,action),(i,t,action,bound)
            n+=1
    assert n>8000
    for token in ('длинно'*2048,'token'*4096):
        x=base[:]
        cert=reader.certify(' '.join(x))
        assert reader.detect(' '.join(x[:2]+[token]+x[2:]))<=cert.insertion


def test_certification_cli(reader,capsys,monkeypatch,tmp_path):
    import json
    from wassermark import text_cli
    path=tmp_path/"input.txt"
    path.write_text("Я ничего не понял и попросил объяснить этот результат снова.")
    monkeypatch.setattr(text_cli,"vocabulary",lambda _:reader.race.tok)
    text_cli.main(["certify","--demo-key","2751","--alpha","0.01",str(path)])
    out=json.loads(capsys.readouterr().out)
    c=reader.certify(path.read_text())
    assert out["worst"]==c.worst and out["profile"]=="S32"
    assert out["certified"]==(c.worst<=.01)
