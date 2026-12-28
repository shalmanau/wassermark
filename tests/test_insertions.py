import numpy as np
import pytest

from research.insertions.edits import plan, divide, EDITS
from research.insertions.pilot import evaluate, size
from wassermark.fractional import mark, detect
from wassermark.assignment import slot_key, transform
from wassermark.smooth import smooth_key, smooth_log


def test_edit_design():
    b=220
    p=plan('val',b,0)
    order=np.random.default_rng(42).permuted(np.broadcast_to(np.arange(12),(b,12)),axis=1)
    for edit in EDITS:
        out=p.apply(order,edit)
        assert out.shape==(b,size(edit))
        assert np.all(np.diff(np.sort(out,axis=1),axis=1)>0)
        if edit!='excerpt':
            base=p.apply(np.broadcast_to(np.arange(12),(b,12)),edit)
            assert np.array_equal(np.sort(out,axis=1),np.sort(base,axis=1))
    replace=p.apply(order,'replace')
    independent=p.apply(order,'independent')
    assert np.array_equal(np.sort(replace,axis=1),np.sort(independent,axis=1))
    assert np.array_equal(replace<12,np.take_along_axis(p.keep,order,axis=1))
    assert np.array_equal(replace[replace<12],independent[independent<12])
    assert np.count_nonzero((replace>=12)!=(independent>=12))>400


def test_division():
    b=4
    a=np.arange(b*15*2).reshape(-1,2,1)
    x=divide(a)
    assert x.shape==(b,15,2,1)
    np.testing.assert_array_equal(x[:,:12].reshape(-1),a[:b*12].reshape(-1))
    np.testing.assert_array_equal(x[:,12:].reshape(-1),a[b*12:].reshape(-1))
    with pytest.raises(ValueError):
        divide(a[:-1])


@pytest.mark.parametrize('edit',EDITS)
def test_scalar(edit):
    seed=99
    b,d=3,24
    x=np.random.default_rng(431).normal(size=(b,15,2,d))
    mask=plan('val',b,0)
    out=evaluate(x,mask,seed,batch=2,views=(1,),edits=(edit,))[1,edit]
    key=slot_key(seed,6,d)
    order=np.stack([mark(row[:12,0],key) for row in x])
    for j,ids in enumerate([np.tile(np.arange(12),(b,1)),order]):
        for i,idx in enumerate(mask.apply(ids,edit)):
            assert out['U_linear6'][i,j]==pytest.approx(detect(x[i,idx,1],key).z,abs=1.e-8)
            if j==0:
                rows=transform(x[i,idx,1])
                for name,profile in [('M','ma1'),('W','iid')]:
                    scores=rows@smooth_key(seed,12,d,profile).T
                    assert out[name+'_dp'][i,j]==pytest.approx(float(smooth_log(scores,profile)),abs=1.e-8)
