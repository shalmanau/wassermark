import numpy as np
import pytest

from research.assignment.generated import all_scores, metrics_rows, nonempty_count, read_views, compare_c1
from research.assignment.design import attacks
from wassermark.assignment import slot_key
from wassermark.fractional import mark, detect


def test_read_views_and_first_draw(tmp_path):
    x=np.random.default_rng(42).normal(size=(2,12,4,384))
    x/=np.linalg.norm(x,axis=-1,keepdims=True)
    file=tmp_path/'sample.npz'
    np.savez(file,en=x,de=x,ru=x)
    views=read_views(file,2,4)
    for y in views.values():
        np.testing.assert_array_equal(y,x[:,:,0])
    with pytest.raises(ValueError):
        read_views(file,2,1)
    np.savez(file,en=x,de=x)
    with pytest.raises(ValueError):
        read_views(file,2,4)


def test_mask_after_generation():
    x,y=np.random.default_rng(42).normal(size=(2,4,12,384))
    x/=np.linalg.norm(x,axis=-1,keepdims=True)
    y/=np.linalg.norm(y,axis=-1,keepdims=True)
    plans=attacks('sci',12,4)
    out=all_scores(x,y,2027,plans,labels=('en','de'))
    key=slot_key(2027,6,384)
    order=np.array([mark(v,key) for v in x])
    for label,plan in plans.items():
        name='de' if label=='none' else 'de_'+label
        if label=='shuffle':
            assert name not in out
            continue
        observed=plan.apply(order)
        for i,ids in enumerate(observed):
            assert out[name]['U_linear6'][i,1]==pytest.approx(detect(y[i,ids],key).z)
    small={'de_delete':{'U_linear6':out['de_delete']['U_linear6']}}
    rows=list(metrics_rows(small,dict(seed=2027)))
    assert len(rows)==2 and rows[0]['lists']==4 and rows[0]['m']==9


def test_nonempty_metadata_differs_between_pilots():
    assert nonempty_count(dict(n=384,nonempty=1.),'q2')==384
    assert nonempty_count(dict(n=384,nonempty=1),'q3')==1
    with pytest.raises(ValueError):
        nonempty_count(dict(n=384,nonempty=2),'q2')
    with pytest.raises(AssertionError):
        compare_c1([],[],'ar','completion')
