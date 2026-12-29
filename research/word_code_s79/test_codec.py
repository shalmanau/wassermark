from dataclasses import dataclass
from itertools import product
import random

import pytest

from .codec import Book, MODES, WEIGHTS, SearchLimit, words


@dataclass(frozen=True)
class Option:
    seq: tuple
    text: str
    edits: int


def toy(widths=(3,2,4,3),seed=79):
    rng=random.Random(seed)
    vocabulary="большой дом шкаф поле река деревня заяц земля круг лес тетрадь мост город".split()
    out=[]
    for i,w in enumerate(widths):
        row=[]
        for j in range(w):
            seq=tuple(rng.choices(vocabulary,k=rng.randint(3,10)))
            row.append(Option(seq," ".join(seq)+(".\n\n" if i%2 else ". "),j))
        out.append(row)
    return out


def exhaustive(book,rows,budget):
    obs={}
    for path in product(*(range(len(g)) for g in rows)):
        picked=[g[j] for g,j in zip(rows,path)]
        n=sum(x.edits for x in picked)
        if n>budget:
            continue
        seq=tuple(w for v in picked for w in v.seq)
        if len(seq)<10:
            continue
        z,_=book.trace(seq)
        obs[z]=min(obs.get(z,(budget+1,())),(n,path))
    return obs


@pytest.mark.parametrize("mode",MODES)
@pytest.mark.parametrize("weights",WEIGHTS)
def test_all_paths_and_cost(mode,weights):
    for seed in (1,5,21):
        row=toy(seed=seed)
        book=Book(seed,mode=mode,weights=weights)
        obs=exhaustive(book,row,4)
        sample=sorted(obs)[len(obs)//2]
        for value in ("h","ш","hu","mark"):
            start,width=book.bands[value]
            z=(start-sample)%book.p
            author=Book(seed,mode=mode,weights=weights,shift=z)
            outcome=author.analyze(row,value,4)
            assert all(len({(q-i)%book.p for q in obs for i in range(w)})==hits
                       for w,hits in outcome.fractions.items())
            expected=min(obs[q] for q in obs if (q+z-start)%book.p<width)
            result=outcome.result
            assert (result.edits,result.path)==expected
            assert result==author.write(row,value,4)
            assert value==author.read(result.text)
            assert value==author.read("\n".join(words(result.text.upper())))
            assert result.text=="".join(g[j].text for g,j in zip(row,result.path))
            seq=words(result.text)
            if mode!="dense":
                assert 5*len(result.positions)<=len(seq)
                for i in range(len(seq)):
                    if i not in result.positions:
                        seq[i]="замена"
                        assert author.decode(seq)==value
                        assert author.trace(seq)[1]==result.positions


def test_no_content_and_limits():
    b=Book(11)
    assert b.read("42") is None
    with pytest.raises(SearchLimit):
        b.analyze(toy(),"h",4,max_work=1)
    with pytest.raises(ValueError):
        b.analyze([[Option(("слово",),"другое",0)]],"hu",2)
    assert b.analyze(toy((1,1)),"h",0).result is None


def test_short_bands_and_masks():
    b=Book(771,mode="adaptive",weights="short")
    assert len(b.bands)==736 and b.p==121200
    assert b.ids.count("mark")==64 and b.ids.count("ш")==8 and b.ids.count("h")==8
    for seed in range(8):
        for mode in ("adaptive","grid"):
            b=Book(seed,mode=mode)
            for n in range(10,110):
                seq=["имя"]*n
                state,pos=b.trace(seq)
                assert len(pos)<=n//5
                t=tuple((x if i in pos else "новый") for i,x in enumerate(seq))
                assert (state,pos)==b.trace(t)



@pytest.mark.parametrize("weights",WEIGHTS)
def test_strict(weights):
    from .strict import Strict,syndrome
    rows=toy()
    b=Strict(71,weights=weights)
    all_seen=set()
    for c in b.centers:
        assert syndrome(c)==0
        all_seen.add(c)
        all_seen.update(c^(1<<i) for i in range(b.r))
    assert len(all_seen)==len(b.ids)*(b.r+1)<=b.p//100
    orders=exhaustive(b,rows,4)
    for value in ("mark","h","ш","hu"):
        start,width=b.bands[value]
        shift=min(orders)^b.centers[start]
        book=Strict(71,weights=weights,shift=shift)
        got=book.write(rows,value,4)
        assert (got.edits,got.path)==min(orders[t] for t in book._targets(start,width)
                                            if t in orders)
        assert book.read(got.text)==value
        a=words(got.text)
        for i in range(len(a)):
            for change in ("утро","вечер","время"):
                assert book.decode(a[:i]+[change]+a[i+1:])==value
