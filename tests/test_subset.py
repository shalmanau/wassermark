import numpy as np
import pytest
from scipy.optimize import linear_sum_assignment
from research.assignment.design import attacks
from research.assignment.subset import conditional_matrix, evaluate,indices
from wassermark.assignment import assign_items,evidence_log,slot_key,slot_scores
from wassermark.edges import edge_key,edge_scores,exact,path_z

def test_conditional_reuses_only_invariant_denominator():
    rng=np.random.default_rng(42)
    values=rng.normal(size=(8,9,12))
    orders=[rng.permuted(np.broadcast_to(np.arange(9),(8,9)),axis=1) for _ in range(3)]
    result=conditional_matrix(values,orders)
    for i,x in enumerate(values):
        for j,order in enumerate(orders):
            assert result[i,j]==pytest.approx(evidence_log(x[order[i]],conditional=True),abs=1.e-11)

def test_subset_matches_individual_controls():
    rng=np.random.default_rng(53)
    x=rng.normal(size=(16,8,2,16))
    seed=1234567
    key=slot_key(seed,8,16)
    q=edge_key(seed,16)
    selected=indices(16,3)
    assert selected.tolist()==[0,1,2,8,9,10]
    plans=attacks('rus',8,16)
    out=evaluate(x.reshape(-1,2,16),'rus',n=8,seed=seed,half=3,batch=4)
    for i,j in enumerate(selected):
        source=x[j,:,0]
        orders=dict(W_cond=assign_items(source,key),R_cond=assign_items(source,key,whiten=False),
                    H7_X=exact(edge_scores(source,q)),simple_refit=linear_sum_assignment(key@source.T,maximize=True)[1])
        for cond,results in out.items():
            items=x[j,:,int(cond.startswith('trans'))]
            plan=plans[cond.split('_')[1] if '_' in cond else 'none']
            for method,order in orders.items():
                for label,a in enumerate((np.arange(8),order)):
                    row=items[a[plan.keep[j,a]][plan.positions[j]]]
                    if method=='H7_X':
                        ref=path_z(edge_scores(row,q))
                    elif method=='simple_refit':
                        cols=linear_sum_assignment(row@key.T,maximize=True)[1]
                        ref=-sum(c>d for k,c in enumerate(cols) for d in cols[k+1:])
                    else:
                        ref=evidence_log(slot_scores(row,key,whiten=method=='W_cond'),conditional=True)
                    assert results[method][i,label]==pytest.approx(ref,abs=1.e-9)

def test_merge_safety_and_gates():
    from research.assignment.comparisons import merge,external_report,diagnostics,subset_report
    r=np.random.default_rng(1285)
    x=r.normal(size=(300,2))
    good=x.copy()
    good[150:,1]+=10
    other=x.copy()
    other[150:,1]=-100
    scores={}
    for s in ('trans','trans_delete','trans_swap'):
        merge(scores,{s:dict(W_dp=good,M_dp=good,W_linear=good,M_linear=good,W_cond=good,
                             W_diag=other,M_diag=other,H7_X=good,semfield_blocks3=other,
                             raw_rank=other,raw_trend=other,U_linear6=good)})
    with pytest.raises(ValueError):
        merge(scores,{'trans':{'W_dp':good}})
    with pytest.raises(ValueError):
        merge(scores,{'trans':{'other':x[:20]}})
    with pytest.raises(ValueError):
        external_report({'rus':scores})
    both=external_report(dict(rus=scores,qqp=scores))
    assert all(x['passed'] for x in both['comparisons'])
    assert subset_report(scores)['path_pass']
    assert diagnostics(scores,scores)['linear']['W_linear']['useful']
