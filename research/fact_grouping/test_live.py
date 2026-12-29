import json
import math

import numpy as np
from scipy.integrate import quad

from research.fact_grouping.geometry import centered, unit, critical, pvalue
from research.fact_grouping.live_measure import hit, resize
from research.fact_grouping.limits import intersection, bound, one_word, mst_angles
from research.fact_grouping.live_paths import HERE, sources, segments


def test_reconstruct_real_paths():
    mt = json.loads((HERE/'live_mt.json').read_text())['translations']
    docs = list(sources())
    for _, info, paths, widths in docs:
        assert info['votes']==3
        assert np.all(widths.sum(axis=1)==info['m'])
        for path in paths:
            assert segments(' '.join(path)) == list(path)
            de = [mt[t] for t in path]
            assert segments(' '.join(de)) == de
    assert [len(paths) for _,_,paths,_ in docs]==[3,11]


def test_extension_is_projective():
    rng = np.random.default_rng(5151)
    for n in (7,8):
        raw=rng.normal(size=(8,n))
        extended=resize(raw,16,5,45)
        for k in range(3,17):
            np.testing.assert_array_equal(resize(raw,k,5,45),resize(extended,k))
        sizes = rng.integers(10,151,size=(8,n))
        assert np.array_equal(hit(sizes,raw,.01),
                              [pvalue(x,g)<=.01 for x,g in zip(sizes,raw,strict=True)])


def test_one_word_certificate():
    rng=np.random.default_rng(5152)
    n=6
    raw=rng.normal(size=(400,n))
    keys=unit(centered(raw))
    s=rng.integers(15,100,size=(400,n))
    tau=critical(n,.2)
    exact=np.ones(len(s),bool)
    for j in range(n):
        for d in range(-4,16):
            changed=s.copy()
            changed[:,j]+=d
            exact &= hit(changed,raw,.2)
    assert exact.any()
    np.testing.assert_array_equal(exact,one_word(s,[s-4,s+15],keys,tau))


def test_joint_probability_and_coverage():
    for n in (5,7,10):
        tau = critical(n,.01)
        theta=np.linspace(0,math.pi,15)
        low, high=intersection(theta,n,tau)
        actual=np.array([quad(lambda x:(max(0.,1-(tau/math.cos(x))**2))**((n-3)/2)/math.pi,
            t/2,math.acos(tau))[0] if t<2*math.acos(tau) else 0. for t in theta])
        assert (low <= actual+1e-10).all() and (actual<=high+1e-10).all()
        assert abs(actual[0]-.01)<1.e-10
        x=np.tile(np.arange(1,n+1),(5,1))
        b=bound(x)
        assert .01-1.e-10<=b['hunter']<.0101
    assert bound(np.ones((5,6)))['hunter']==0.
    # An independent Prim reference by a brute minimum over two-edge trees.
    a=np.array([[1.,0.],[0.,1.],[2**-.5,2**-.5]])
    np.testing.assert_allclose(sum(mst_angles(a)),math.pi/2)
