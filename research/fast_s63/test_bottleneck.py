import pytest
from research.fast_s63.bottleneck import exact, holm, paired, passed, results


def test_strict_disjoint_failures():
    item=passed("11011","10111")
    assert item['C'] and not item['S'] and not item['T']
    assert passed("11101","11111")["except_E"]
    with pytest.raises(ValueError):
        passed("111","11111")


def test_paired_statistics():
    table=paired([0,0,0,1],[1,1,1,1])
    assert exact(table)==.25
    assert exact(paired([1],[1]))==1
    assert holm(dict(a=.04,b=.01,c=.055))==dict(a=.08,b=.03,c=.08)


def test_same_questions_not_pooled():
    evidence=results()
    for model in evidence['groups'].values():
        assert sum(len(v) for v in model['cross'].values())==12
        full=model['counts']['full']
        assert full==len(model['cross']['11'])
        assert full<=model['counts']['except_E']<=model['counts']['S']
