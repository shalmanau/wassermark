"""Agreement-only controls. No model or corpus download needed."""
from itertools import product

import pytest

from research.prose_model.agreed import (
    Agreed,ALPHABETS,dyadic,enumerate_labels,interval,number,payload,
)
from research.prose_model.anchors import Reader
from research.prose_model.codec import SIZE
from research.prose_model.neutral import neutral_move
from research.prose_model.priced import prepare
from research.prose_model.test_priced import sample_grid
from research.prose_model.test_trees import clause


@pytest.mark.parametrize("fmt",list(ALPHABETS))
def test_exact_partition(fmt):
    pos=0
    M=ALPHABETS[fmt]
    for i in range(M):
        value=payload(fmt,i)
        assert i==number(fmt,value)
        a,b=interval(fmt,value)
        assert a==pos and a*M//SIZE==i and (b-1)*M//SIZE==i
        for high,ignored in dyadic(a,b):
            assert high<<ignored==pos
            pos+=1<<ignored
        assert pos==b
    assert pos==SIZE


@pytest.mark.parametrize("fmt",list(ALPHABETS))
def test_agreed_exhaustive(fmt):
    grid=sample_grid()
    rows=list(product(*grid))
    k=bytes(32)
    app=Agreed(k,fmt)
    with pytest.raises(ValueError):
        app.read("!?")
    assert len(app.read("Проверки подлинности в этом режиме нет."))==2
    for budget,cap in ((0,0),(2,105),(3,150),(7,300)):
        best={}
        for path in rows:
            text=" ".join(x["text"] for x in path)
            price=sum(x["price"] for x in path)
            edits=sum(x["cost"] for x in path)
            code=app.read(text)
            if price<=cap and edits<=budget:
                best[code]=min(best.get(code,(100000,100000)),(price,edits))
        reader=Reader(k)
        state=prepare(grid,reader,budget)
        labels=enumerate_labels(reader,state,budget,cap)
        assert labels[fmt]=={number(fmt,b) for b in best}
        for b in [*best,b"hu"]:
            hit=app.choose(grid,state,budget,cap,b)
            assert best.get(b)==(None if hit is None else (hit["price"],hit["cost"]))


def test_keep_time_groups_intact():
    source=clause()
    assert neutral_move(source,(2,3,0,1,4),())
    assert not neutral_move(source,(3,2,0,1,4),())
    assert not neutral_move(source,(1,0,3,2,4),())
