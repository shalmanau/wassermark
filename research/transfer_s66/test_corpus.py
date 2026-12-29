from research.conditional_pivot_s62.beta.partition import Partition
from research.conditional_pivot_s62.factor import Factor
from research.transfer_s66.corpus import subsample, compile_rows
from research.word_calibration.data import fingerprint


def test_slicing():
    old="слово "*160
    a="тест "*160
    b="книга "*161
    c="свет "*47
    d="цвет "*48
    source=[old+" другое",a,a.upper(),b+" буква",b,c,d]
    blocked={fingerprint(old)}
    rows,stats=subsample(source,blocked,62)
    assert stats["n"]==stats["available"]==3
    assert (stats["prior"],stats["short"],stats["repeated"])==(1,1,2)
    assert sorted(len(s.split()) for s in rows)==[48,160,160]
    assert subsample(source,blocked,1)[1]["n"]==0


def test_group_repeatability():
    profile=Partition(Factor({("one",2):1.,("two",1):2.}),[[0,1]])
    source=[("old",["one two "*6,"one two one three "*3],{}),("new",["two one three one "*4],{})]
    c=compile_rows(profile,source,{"one":1,"two":2,"three":3}.__getitem__)
    assert c.n.tolist()==[2,4,4]
    assert (c.rare.toarray()[1]==c.rare.toarray()[2]).all()
    assert c.frequent.nnz==6 and c.rare.nnz==4
    assert c.parts["new"]==slice(2,3)
