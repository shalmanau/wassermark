"""Numerical cross-checks of the vectorized evaluator without reading H5c data."""
from itertools import permutations
import numpy as np
import pytest

from research.assignment.batch import (
    SKIP,evaluate_batch,normalized,optimal,kendall,project,embed,score,gather
)
from research.assignment.design import attacks,row_order
from wassermark.assignment import assign_items,slot_key,slot_scores,_optimal,evidence_log
from wassermark.semantic import detect_order,watermark_order,positional_z,order_key
from wassermark.smooth import smooth_key,smooth_log


@pytest.mark.parametrize('m,n',[(2,2),(2,3),(3,3),(4,6),(8,12),(12,12),(12,16)])
def test_unique_and_gap(m,n):
    rng=np.random.default_rng(m+n*17)
    cases=rng.normal(size=(80,m,n))
    cases[:35]=rng.integers(-2,3,size=cases[:35].shape)
    cases[35]=0
    cases[36,:,0]=1
    cases[36,:,1:]=1-1.e-12
    cols,good=optimal(cases)
    for i,case in enumerate(cases):
        expected=_optimal(case,True)
        assert bool(good[i])==(expected is not None)
        if expected is not None:
            np.testing.assert_array_equal(cols[i],expected[1])


@pytest.mark.parametrize('m,n',[(2,2),(2,3),(3,3)])
def test_ties_exhaustive_binary(m,n):
    a=np.arange(2**(m*n),dtype=int)[:,None]
    s=((a>>np.arange(m*n))&1).reshape(len(a),m,n)
    cols,valid=optimal(s)
    scores=np.stack([s[:,np.arange(m),perm].sum(1) for perm in permutations(range(n),m)],axis=1)
    np.testing.assert_array_equal(np.sum(scores==scores.max(1,keepdims=True),axis=1)==1,valid)
    np.testing.assert_array_equal(np.take_along_axis(s,cols[:,:,None],axis=-1).sum((1,2)),scores.max(1))


@pytest.mark.parametrize('m,n',[(4,4),(5,8),(9,12),(16,16)])
def test_vectorized_project(m,n):
    x=np.random.default_rng(42).standard_normal((12,m,26))
    key=slot_key(43,n,x.shape[-1])
    ma=smooth_key(43,n,x.shape[-1],'ma1')
    f=project(x,key)
    for i,sample in enumerate(x):
        for method,k,whiten in [('W',key,True),('R',key,False),('M',ma,True)]:
            s=slot_scores(sample,k,whiten=whiten)
            np.testing.assert_allclose(s,f.slots[method][i],atol=1.e-11,rtol=1.e-11)
            assert f.ok[method][i]


def test_constant_unit_and_repeats_abstain_without_leakage():
    x=np.random.default_rng(17).normal(size=(4,8,24))
    x[0,0]=x[0,1]
    x[1]=0
    x[2,0]=0
    out=dict(evaluate_batch(x,x,2027,attacks('eng',8,4)))
    for k,data in out.items():
        for name,values in data.items():
            assert np.isfinite(values).all()
            assert (values[:3,1]==SKIP).all(),(k,name)


def test_embedding_matches_sorted_and_assigned():
    x,_=normalized(np.random.default_rng(36).normal(size=(7,12,24)))
    key=slot_key(40,12,24)
    ma=smooth_key(40,12,24,'ma1')
    features=project(x,key)
    orders=embed(features)
    for i,sample in enumerate(x):
        for method,k in [('W',key),('R',key),('M',ma)]:
            direct=assign_items(sample,k,whiten=method!='R')
            np.testing.assert_array_equal(orders[method][i],direct)
        for method in ('raw','white'):
            np.testing.assert_array_equal(orders[method][i],
                    watermark_order(sample,key[0],whiten=method=='white'))


def test_order_checks_and_full_direct_path():
    rng=np.random.default_rng(123)
    x,_=normalized(rng.standard_normal((4,8,20)))
    y,_=normalized(.8*x+.2*rng.standard_normal(x.shape))
    plans=attacks('qqp',8,4)
    out=dict(evaluate_batch(x,y,2027,plans))
    key=slot_key(2027,8,20)
    ma=smooth_key(2027,8,20,'ma1')
    for scenario,result in out.items():
        lang,_,noise=scenario.partition('_')
        target=x if lang=='en' else y
        plan=plans[noise or 'none']
        for i,sample in enumerate(x):
            def apply(perm):
                after=perm[plan.keep[i,perm]]
                return target[i,after[plan.positions[i]]]
            natural=apply(np.arange(8))
            for method,k in [('W',key),('R',key),('M',ma)]:
                marked=apply(assign_items(sample,k,whiten=method!='R'))
                for col,t in enumerate((natural,marked)):
                    s=slot_scores(t,k,whiten=method!='R')
                    expected=smooth_log(s,'ma1') if method=='M' else evidence_log(s)
                    assert result[method+'_dp'][i,col]==pytest.approx(expected,abs=1.e-10)
                    assert result[method+'_diag'][i,col]==pytest.approx(
                        np.trace(s)/np.sqrt(len(s)-int(method=='M')))
                    idx=_optimal(s,True)[1]
                    assert result[method+'_refit'][i,col]==kendall(idx[None])[0]
            for method in ('white','raw'):
                marked=apply(watermark_order(sample,key[0],whiten=method=='white'))
                for col,t in enumerate((natural,marked)):
                    direct=detect_order(t,key[0],whiten=method=='white')
                    assert result[method+'_rank'][i,col]==-direct.inversions
                    if method=='raw':
                        assert result['raw_trend'][i,col]==pytest.approx(positional_z(t,key[0]))


@pytest.mark.parametrize('n',[8,12,16])
def test_design_no_overlap_and_distortions(n):
    ids=row_order('deu',4800)
    assert not set(ids[:2400]).intersection(ids[2400:])
    np.testing.assert_array_equal(ids,row_order('deu',4800))
    assert not np.array_equal(ids,row_order('rus',4800))
    plans=attacks('deu',n,len(ids)//n)
    base=np.broadcast_to(np.arange(n),(len(ids)//n,n))
    order=np.random.default_rng(39).permuted(base,axis=1)
    for name,p in plans.items():
        before=p.apply(base)
        after=p.apply(order)
        np.testing.assert_array_equal(np.sort(before,axis=1),np.sort(after,axis=1))
        if name=='swap':
            assert np.all(np.abs(before-base)<=1)
            assert np.all((base!=before).sum(axis=1)==n//2)
        if name=='delete':
            assert before.shape[1]==3*n//4
