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


def test_near_rank_boundary_and_ties():
    x=np.eye(8,10)[None].repeat(4,axis=0)
    x[:,-1]=x[:,0]
    x[:,-1,-1]=[0.,1.e-7,1.e-6,1.e-5]
    key=slot_key(100,8,10)
    f=project(x,key)
    for i,sample in enumerate(x):
        ref=slot_scores(sample,key)
        assert f.valid['W'][i] == (ref is not None)
        if ref is not None:
            np.testing.assert_allclose(f.slots['W'][i],ref,atol=1.e-9)
    # A degenerate *key* must prevent embedding, but a valid observation
    # still has a well-defined score without re-solving the optimization.
    x=np.eye(8,10)[None]
    tied=np.broadcast_to(key[0],key.shape)
    f=project(x,tied)
    assert not f.ok['W'][0] and f.valid['W'][0]
    observed=score(f,embed(f))
    assert observed['W_dp'][0]!=SKIP
    assert observed['W_refit'][0]==SKIP


def test_discrete_boundary_has_exact_expected_level():
    from research.assignment.analysis import rank_weight,rank_cdf,null_p
    for m in (3,8,9,12,16):
        cdf=rank_cdf(m)
        counts=np.diff(np.r_[0.,cdf])
        scores=-np.arange(len(cdf))
        for alpha in (.001,.01,.05):
            assert counts@rank_weight(scores,m,alpha)==pytest.approx(alpha,abs=1.e-14)
        _,p=null_p('raw_rank',scores,m,m)
        np.testing.assert_allclose(p,cdf)
        for method in ('raw_rank','W_diag','white_trend','W_refit','M_diag','R_dp'):
            assert null_p(method,np.asarray([SKIP]),m,m)[1][0]==1.


def test_disjoint_calibration_and_conservative_ties():
    from research.assignment.analysis import decisions,summary_blocks
    a=np.arange(200,dtype=float)[:,None].repeat(2,axis=1)
    a[:100,1]=10000
    a[100:,0]=99
    a[100:,1]=99
    a[101,1]=101
    t,hit=decisions(a,.01)
    assert t==99
    assert hit.sum()==1 and hit[1,1]
    result=list(summary_blocks({'en':{'W_diag':a}},'bel',12,2027,secondary=False))
    assert len(result)==2 and result[0]['tp']==1 and result[0]['fp']==0
    assert result[1]['mode']=='insufficient' and result[1]['tpr'] is None


def test_primary_has_no_posthoc_switching():
    from research.assignment.analysis import confirm
    null=np.arange(400,dtype=float)%100
    def make(n):
        pos=np.zeros(400)
        pos[200:200+n]=110
        return np.column_stack([null,pos])
    data={'trans_delete':{'W_dp':make(150),'W_diag':make(25),'raw_trend':make(181)},
          'trans':{'W_dp':make(175),'raw_rank':make(122)}}
    result=confirm(data,draws=500)
    assert result['passed']
    assert [r['meets_margin'] for r in result['comparisons']]==[True,True,False]
    data['trans']['raw_rank']=make(169)
    assert not confirm(data,draws=500)['passed']
    data['trans']['raw_rank']=make(122)
    data['trans']['raw_rank'][200:240,0]=110
    assert not confirm(data,draws=500)['passed']


def test_synthetic_end_to_end_and_batch_stability(tmp_path):
    import csv
    from research.assignment.heldout import evaluate,save_scores,load_scores,publish_csv
    from research.assignment.analysis import summary_blocks
    data=np.random.default_rng(42).standard_normal((12*204,2,17))
    x=evaluate(data,'eng',12,2027,batch=128)
    y=evaluate(data,'eng',12,2027,batch=29)
    assert len(x)==7
    save_scores(tmp_path,'eng',12,2027,x)
    z=load_scores(tmp_path/'eng-12-2027.npz')
    for scenario,result in x.items():
        for m,a in result.items():
            np.testing.assert_array_equal(a,z[scenario][m])
            np.testing.assert_allclose(a,y[scenario][m],atol=1.e-9,rtol=1.e-9)
    rows=list(summary_blocks(x,'eng',12,2027))
    publish_csv(tmp_path/'test.csv',rows)
    with (tmp_path/'test.csv').open() as fp:
        table=list(csv.DictReader(fp))
    assert len(rows)==len(table)==7*13*2*2
    assert {r['mode'] for r in table}=={'gaussian','gaussian_mc','cal','insufficient','markov','uniform_order'}
