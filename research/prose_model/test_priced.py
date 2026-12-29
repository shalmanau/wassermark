"""Small brute-force controls for the two preset S56-M5 decoders."""
from dataclasses import replace
from itertools import product

import pytest

from research.prose_model.anchors import symbols,parity_count
from research.prose_model.codec import OUTCOMES, SIZE, counts
from research.prose_model.m5 import constraints,fits
from research.prose_model.order import Law,corpus
from research.prose_model.priced import (
    OFFSET,TOTAL_WIDE,PricedReader,blocks,cardinality,prepare,select,wide_decode,ResourceLimit,
)
from research.prose_model.test_trees import clause,reorder
from wassermark.wordcode import words


def expand(bits,v,wide):
    return [(s<<w)+i for s,w in blocks(wide,bits,v) for i in range(1<<w)]


def test_disjoint_mapping():
    assert TOTAL_WIDE/SIZE<.01 and 8*OUTCOMES<=OFFSET
    for bits,payloads in [(0,[None]),(8,[0,127,255]),(16,[0,0x6161,0x7a7a,0x6875,0xffff])]:
        for v in payloads:
            assert expand(bits,v,False)==symbols(bits,v)
            wide=expand(bits,v,True)
            assert all(wide_decode(x)==(bits,v) for x in wide)
            assert len(wide)==(1032 if len(symbols(bits,v))>1 else 8)
    for x in range(OUTCOMES):
        assert wide_decode(8*x)==wide_decode(8*x+7)
    assert wide_decode(8*OUTCOMES) is None
    assert wide_decode(OFFSET-1) is None
    assert wide_decode(OFFSET+1024*26**2) is None


def sample_grid():
    def row(*values):
        return [dict(text=t,cost=c,price=p) for t,c,p in values]
    return [
        row(("Дом был здесь.",0,0),("Здесь был дом.",2,120),("Дом здесь был.",2,1)),
        row(("Дом был высок.",0,0),("Высок был дом.",2,10)),
        row(("Там был лес.",0,0),("Лес был там.",1,130)),
        row(("Лес шумел.",0,0),("Шумел лес.",2,30)),
    ]


def test_private_coordinates_bound():
    rows=sample_grid()
    for b in (0,1,2,4,8):
        true_n=parity_count(rows,b,"pair")
        assert 1<=cardinality(rows,b)<=true_n<=cardinality(rows,b,private=False)==counts(rows,b)
        assert 1<=cardinality(rows,b,5)<=cardinality(rows,b,5,False)


@pytest.mark.parametrize("wide",[False,True])
@pytest.mark.parametrize("weighted",[False,True])
def test_priced_matches_direct_enumeration(wide,weighted):
    rows=sample_grid()
    paths=[(" ".join(v["text"] for v in seq),sum(v["cost"] for v in seq),
            sum(v["price" if weighted else "cost"] for v in seq)) for seq in product(*rows)]
    # Include a deliberately colliding option with higher edit cost and lower price.
    rows[0].append(dict(text=rows[0][1]["text"],cost=4,price=2))
    paths.extend([(" ".join(v["text"] for v in seq),sum(v["cost"] for v in seq),
            sum(v["price" if weighted else "cost"] for v in seq))
           for seq in product([rows[0][-1]],*rows[1:])])
    targets=expand(16,0x6875,wide)
    base=PricedReader(bytes(32),wide=wide)
    for i,(text,_,_) in enumerate(paths):
        s=base.fragment(words(text))^targets[-1-i]
        reader=PricedReader(s.to_bytes(4,"little")+bytes(28),wide=wide)
        for limit in (2,4,6,9):
            goal=min(((p,d) for t,d,p in paths if d<=limit and reader.detect(t)==(16,0x6875)),default=None)
            result=select(reader,rows,prepare(rows,reader,limit,weighted),limit,16,0x6875)
            assert goal==(None if result is None else (result["score"],result["cost"]))
    with pytest.raises(ResourceLimit):
        prepare(rows,base,25,cap=1)


def test_constraints_on_function_word_spans():
    old=clause()
    fixed=constraints(old)
    assert fits(old,old,fixed)
    assert not fits(old,reorder(old,(0,2,1,3,4)),fixed)
    assert not fits(old,reorder(old,(0,1,3,2,4)),fixed)
    assert fits(old,reorder(old,(2,3,0,1,4)),fixed)
    own=(replace(old[0],text="Её",pos="PRON"),*old[1:])
    assert not fits(own,reorder(own,(0,2,1,3,4)),constraints(own))


def test_model_tracks_order_without_words(tmp_path):
    raw=b"# example\n1\tX\tx\tNOUN\t_\tCase=Nom\t2\tnsubj\t_\t_\n2\tY\ty\tVERB\t_\t_\t0\troot\t_\t_\n"
    nodes=list(corpus(raw))[0]
    assert all(not x.text and not x.lemma for x in nodes)
    law=Law()
    for _ in range(10):
        law.add(nodes)
    assert law.price(nodes)<law.price(reorder(nodes,(1,0)))
    path=tmp_path/"test.gz"
    info=law.dump(path,"synthetic")
    law2,info2=Law.load(path)
    assert info==info2 and law2.price(nodes)==law.price(nodes)
