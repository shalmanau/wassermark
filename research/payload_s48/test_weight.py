"""Law and adversarial envelope tests, independent of the text models."""
from itertools import product

import numpy as np
import pytest

from .code import LAW, W, symbols
from .conditional import probabilities
from .trace import Tape
from .weight_law import MIX, counts, envelope, limits


def test_posterior_law_for_won_lost_and_skipped_clocks():
    tape = Tape.empty(9)
    for i, params in enumerate(((0.,1.,1.,True),(.14,.22,.52,True),(.11,.75,1.,False),
                                (1.,.55,.5,False),(.2,0.,.5,False),(.9,.83,.002,True),
                                (0.,.231,1.,True),(0.,1.,.92,False))):
        tape.observe(i,*params)
    pmf = probabilities(tape)
    assert np.allclose(pmf[[0,8]],1./32.,atol=2e-15)
    rng = np.random.default_rng(413)
    seen = tape.times(rng.random((160000,9)),rng.exponential(size=(160000,9)))
    for i, row in enumerate(pmf):
        got = np.bincount(symbols(seen[:,i]),minlength=32)/len(seen)
        assert np.max(abs(got-row))<.0036


def test_mixed_thresholds_by_independent_convolution():
    for a,b in ((0,0),(0,14),(3,3),(8,0),(10,9),(50,61)):
        distribution = np.ones(1)
        for j in [1]*a+[2]*b:
            distribution = np.convolve(distribution,np.bincount(j*W)/32.)
        true = np.r_[distribution[::-1].cumsum()[::-1],0.]
        upper = MIX.tail(a,b,np.arange(len(true)))
        assert np.all(upper>=true-1e-14)
        assert np.all(upper<=true+2.1e-10)
        for alpha in (.01,.001):
            for d,t in zip((0,8,16),MIX.cuts(a,b,alpha),strict=True):
                exact = int(np.flatnonzero(true*3*(1<<d)<=alpha)[0])
                assert t==exact
                if b==0:
                    assert t==LAW.cutoff(a,d,alpha)


@pytest.mark.parametrize("neighbor",[False,True])
def test_one_arbitrary_symbol_and_new_profile_including_next_word(neighbor):
    rng = np.random.default_rng(142)
    n = 9
    for _ in range(10):
        coeff = rng.integers(3,size=n)
        true = rng.integers(32,size=(4,n))
        wrong = rng.integers(32,size=(4,n))
        own = W[true]@coeff
        other = W[wrong]@coeff
        need,cost = envelope(coeff,W[true],.01,neighbor=neighbor)
        k = np.asarray(MIX.cuts(*counts(coeff),.01))
        exact = np.tile(k,(4,1))
        worst = np.tile(k[:,None]-k[None,:],(4,1,1))
        for i in range(n):
            change = (neighbor and i+1<n)
            for u,v in product(range(3),range(3) if change else [None]):
                after = coeff.copy()
                after[i] = u
                if change:
                    after[i+1] = v
                cuts = np.asarray(MIX.cuts(*counts(after),.01))
                # All 32 true letters. Rival differences remain fixed.
                t = W[true]@after - u*W[true[:,i]]
                r = W[wrong]@after - u*W[wrong[:,i]]
                delta = (wrong[:,i] ^ true[:,i])[:,None]
                t_all = t[:,None]+u*W
                r_all = r[:,None]+u*W[delta ^ np.arange(32)]
                lost = own-t_all.min(axis=1)
                exact = np.maximum(exact,lost[:,None]+cuts[None,:])
                harm = ((own-other)[:,None]-t_all+r_all).max(axis=1)
                worst = np.maximum(worst,harm[:,None,None]+cuts[None,:,None]-cuts[None,None,:])
        assert np.array_equal(exact,need)
        assert np.all(worst<=cost)
        above = limits(coeff,W[true],.01,neighbor=neighbor)
        for j in (1,2):
            assert above[str(8*j)]["robust_high"]==np.mean(own>=exact[:,j])


def test_repeated_score_is_not_a_repeated_null():
    from .code import all_scores, project, index
    from .weighted import weighted, sums
    rng = np.random.default_rng(411)
    n = 54
    rows = rng.integers(1<<17,size=(n,5))
    x = project(rows,index(16,0)) ^ 31
    coeff = np.full(n,2)
    ordinary = all_scores(x,rows)
    doubled = sums(x,rows,coeff)
    for k in ordinary:
        assert np.array_equal(doubled[k],2*ordinary[k])
    hit = weighted(x,rows,coeff,neighbor=True)
    assert hit.detected and hit.bits==16 and hit.value==0 and hit.certified
    assert weighted(x,rows,np.zeros(n,dtype=int)).reason=="outside"


def test_feature_locality_and_removed_class():
    from .predict import Counts, Fit
    from .test_trace import Tiny
    tok = Tiny()
    counts = Counts(tok)
    counts.add("Amber and blue games, amber and gold.")
    counts.add("Снег и свет. Свет гаснет. Я сплю.")
    original = counts.features("a series of words goes to its beginning")
    changed = counts.features("a series of mixedlanguages goes to its beginning")
    for neighbor in (False,True):
        fit = Fit.train(original,np.arange(len(original)),neighbor=neighbor)
        altered = np.where(np.any(fit.design(original)!=fit.design(changed),axis=1))[0]
        assert set(altered) <= ({3,4} if neighbor else {3})
        assert set(fit.weights(changed)) <= {0,1,2}


def test_mixed_exact_challengers_against_shortened_family():
    from .code import project, index
    from .weighted import stable
    rng = np.random.default_rng(446)
    n = 15
    candidate = [index(0,None),index(8,0),index(16,0)]
    outcomes = set()
    for _ in range(24):
        coeff = rng.integers(3,size=n)
        x = rng.integers(32,size=n)
        x[:rng.integers(n)] = 31
        rows = rng.integers(1<<17,size=(n,5))
        shifts = project(rows,candidate)
        initial = W[x[:,None]^shifts]
        s = coeff@initial
        clean = s-np.array(MIX.cuts(*counts(coeff),.01))
        top = int(clean.argmax())
        if clean[top]<0 or (clean==clean[top]).sum()!=1:
            continue
        totals = {b:np.array([s[j]]) for j,b in enumerate((0,8,16))}
        for neighbor in (False,True):
            b = (0,8,16)[top]
            ok = stable(x,rows,coeff,neighbor,totals,b,0 if b else None,.01)
            direct = True
            for i in range(n):
                more = neighbor and i+1<n
                for a,c in product(range(3),range(3) if more else [None]):
                    new = coeff.copy()
                    new[i] = 0
                    if more:
                        new[i+1] = c
                    z = new@initial + a*W[np.arange(32)[:,None]^shifts[i]]
                    new[i] = a
                    z -= np.array(MIX.cuts(*counts(new),.01))
                    direct &= bool(np.all((z[:,top]>=0) &
                                   (z[:,top]>np.delete(z,top,axis=1).max(axis=1))))
            assert ok==direct
            outcomes.add(ok)
    assert outcomes=={True, False}
