"""Small independent exhaustive oracles for the forward-local decision problem."""
import itertools

import pytest

from research.fast_s63.guard import Slot, compare, evaluate, optimize, Policy


def slot(i,p):
    return Slot(i,{'a':p,'b':1.-p},'a' if p>=.5 else 'b',max(p,1.-p),True,'a')


def tree(slots,price,prefix,history=()):
    """Walk every outcome and every action without Bellman caches or thresholds."""
    n=len(slots)
    j=len(history)
    if j==n:
        return (sum(x=='delayed' for x in history)*price+
                sum(a==b and a!='delayed' and slots[k].position+1==slots[k+1].position
                    for k,(a,b) in enumerate(zip(history,history[1:]))))
    commit=sum(p*tree(slots,price,prefix,history+(word,)) for word,p in slots[j].mass.items())
    if not history:
        return commit
    if prefix:
        drop=tree(slots,price,prefix,history+('delayed',)*(n-j))
    else:
        drop=tree(slots,price,prefix,history+('delayed',))
    return min(commit,drop)


@pytest.mark.parametrize("prefix",[True,False])
@pytest.mark.parametrize("price",[0.,.01,.4,.8,1.3])
def test_dynamic_against_exhaustive_histories(prefix,price):
    for ids in ((0,1,2,3),(0,1,3,4),(0,2,3,4)):
        for p in itertools.product((.2,.7),repeat=4):
            slots=[slot(i,x) for i,x in zip(ids,p)]
            limits,value=optimize(slots,price,prefix=prefix)
            stats=evaluate(slots,price,Policy(limits=limits,prefix=prefix))
            assert stats['loss']==pytest.approx(tree(slots,price,prefix))
            assert value==pytest.approx(stats['loss'])
            if prefix:
                assert stats['closed']==0
            else:
                assert all(-1e-8<=c<=price+1e-8 for c in limits[1:])
                assert stats['risk']<=price*(len(slots)-1-stats['delayed'])+1e-8


def test_observation_strictly_beats_static_subset():
    slots=[Slot(i,{'a':.1},None,.9,True,'a') for i in [0,1]]
    out=compare(slots,.05,[(0,1)])
    assert out['oracle']['loss']==pytest.approx(.01)
    assert out['adaptive']['loss']==pytest.approx(.005)
    assert out['adaptive']['touched']==1
    assert out['adaptive']['calls']==pytest.approx(.1)


def test_disjoint_positions_and_nonwords_have_no_risk():
    empty=Slot(1,{},None,1.,True,None)
    slots=[slot(0,1.),empty,slot(2,1.),slot(4,1.)]
    out=compare(slots,.01)
    assert out['adaptive']['risk']==out['adaptive']['delayed']==0


def test_third_token_can_make_earlier_skip_optimal():
    slots=[Slot(i,{'a':p},None,.6,True,'a') for i,p in enumerate([1.,.04,1.])]
    out=compare(slots,.05)
    assert out['adaptive']['loss']==pytest.approx(.042)
    assert out['threshold']['loss']==pytest.approx(.042)
    # Strict by arranging that the second token is always one of two words.
    slots=[slot(0,1.),slot(1,.04),slot(2,.0)]
    out=compare(slots,.05)
    assert out['adaptive']['loss']<out['threshold']['loss']
    assert out['adaptive']['closed']==pytest.approx(1.)
    assert out['dynamic_prefix']['closed']==0
