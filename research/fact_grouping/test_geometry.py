from itertools import product
import numpy as np
from research.fact_grouping.geometry import (centered, unit, norm, critical, pvalue,
    cuts, sums, options, signed_distance, evaluate_batch)


def test_all_ordered_paths():
    for m,n,total in ((12,6,141),(18,9,3139),(4,2,3),(8,2,0)):
        c=cuts(m,n)
        exhaustive=np.array([p for p in product((1,2,3),repeat=n) if sum(p)==m]).reshape(-1,n)
        np.testing.assert_array_equal(np.diff(c,axis=1),exhaustive)
        assert len(c)==total
        vals=np.arange(3*m).reshape(3,m)
        length=sums(vals,c)
        if len(c):
            np.testing.assert_array_equal(length.sum(axis=-1),np.tile(vals.sum(axis=1),(len(c),1)))
            for key,group in enumerate(c[:12]):
                np.testing.assert_array_equal(length[key],np.array(
                    [vals[:,a:b].sum(axis=1) for a,b in zip(group,group[1:])]).T)


def test_interleaving_and_invariance():
    rng=np.random.default_rng(51002)
    for n in (6,8,9):
        x=rng.integers(10,110,(n,2,3))
        paths=options(x)
        assert paths.shape==(2**n,3,n)
        for i,k in enumerate(product((0,1),repeat=n)):
            np.testing.assert_array_equal(paths[i],np.array([x[j,t] for j,t in enumerate(k)]).T)
        g=rng.normal(size=n)
        s=x[:,0,0]
        np.testing.assert_allclose(pvalue(s,g),pvalue(7*s.astype(float)**.3,g+9))
        assert pvalue(np.full(n,4.),g)==1
        assert pvalue([0,31,8],g[:3])==1


def test_cap_and_margin():
    rng=np.random.default_rng(51003)
    for n in (6,8,9):
        keys=unit(centered(rng.normal(size=(50000,n))))
        x=centered(rng.normal(size=n))
        z=keys@x
        for alpha in (.01,.001):
            tau=critical(n,alpha)
            good=z>=tau*norm(x)
            deviation=abs(np.mean(good)-alpha)/np.sqrt(alpha*(1-alpha)/len(z))
            assert deviation<5
            distance=signed_distance(z,norm(x),tau)
            np.testing.assert_array_equal(distance>=0,good)
            remainder=unit(x-z[good,None]*keys[good])
            normal=np.sqrt(1-tau*tau)*keys[good]-tau*remainder
            boundary=x-distance[good,None]*normal
            np.testing.assert_allclose((unit(boundary)*keys[good]).sum(axis=-1),tau,atol=1.e-10)
            selected=np.stack([np.broadcast_to(x,normal.shape),boundary+.000001*normal],axis=1)
            hit,cert=evaluate_batch(selected,keys[good],tau)
            assert hit.all() and cert.all()
