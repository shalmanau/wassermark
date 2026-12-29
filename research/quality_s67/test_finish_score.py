from collections import Counter

import pytest

from research.quality_s67.finish_blind import assignments, shared, tag
from research.quality_s67.finish_score import quality, transition, gate


def test_full_answer_duplicate_gets_its_previous_vote():
    rows=[dict(task={'prompt':'q'},profile='test',index='1',
               group={'full':'first second','finish':'first','three':'first'}),
          dict(task={'prompt':'q'},profile='test',index='2',
               group={'full':'first second third','finish':'first second'})]
    original,unique=shared(rows)
    assert len(original)==2 and len(unique)==1
    assert tag('q','first second') in original
    assert tag('q','first') in unique


@pytest.mark.parametrize('n',[0,1,3,46,48])
def test_balanced_duplicate_free_assignments(n):
    rows={str(i):('q',str(i)) for i in range(n)}
    spread=assignments(rows)
    assert spread==assignments(dict(reversed(list(rows.items()))))
    assert Counter(k for keys in spread.values() for k in keys)==Counter({k:2 for k in rows})
    assert max(map(len,spread.values()))<=32
    assert all(len(set(k))==len(k) for k in spread.values())


def test_strict_success_requires_joint_acceptance():
    common,scores=quality(['11101','10111'])
    assert common=='10101' and not scores['CF'] and not scores['LER']
    assert scores['C'] and scores['R']
    with pytest.raises(ValueError):
        quality(['11111'])


def test_paired_counts():
    prev={1:True,2:False,3:True,4:False}
    after={1:True,2:True,3:True,4:True}
    assert transition(prev,after)==dict(gained=[2,4],lost=[],agree_yes=2,agree_no=0,p=.5)
    assert transition(after,after)['p']==1.


def test_joint_gate_cannot_be_replaced_by_improved_form():
    base=dict(C=9,CF=3,clean_CFLER=1,clean=7,worst=4)
    three=base|dict(CF=5)
    trial=three|dict(clean_CFLER=2)
    assert gate(base,three,trial,n=12)
    for k,value in dict(C=8,CF=4,clean_CFLER=1,clean=5,worst=2).items():
        assert not gate(base,three,trial|{k:value},n=12)
