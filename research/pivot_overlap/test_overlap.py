"""Small direct checks for the overlap and calibration calculations."""
from fractions import Fraction
from math import comb

import numpy as np
from scipy.sparse import csr_matrix

from research.word_pivots.batch import required
from research.word_pivots.controls import calibrated
from .variance import ALPHAS, histogram, moments
from .control import rejection_level


def integer_tail(n,s):
    if s<=0:
        return Fraction(1)
    if n==0:
        return Fraction(0)
    return Fraction(sum(comb(n+s-1,j)*7**(n+s-1-j) for j in range(n)),8**(n+s-1))


def joint(n,m,c,alpha):
    k,l = required(n,alpha),required(m,alpha)
    if not c:
        return integer_tail(n,k)*integer_tail(m,l)
    end = max(k,l)
    return integer_tail(c,end)+sum(
          Fraction(comb(s+c-1,s)*7**s,8**(s+c))*integer_tail(n-c,k-s)*integer_tail(m-c,l-s)
          for s in range(end))


def fixture():
    x = np.array([[1,0,0,0,0,0],[1,1,1,0,0,0],[1,0,0,0,0,1],[1,0,0,0,0,1],
                  [1,1,0,0,1,1],[0,0,0,1,1,1],[0,0,0,0,0,0]],dtype=np.int32)
    return x


def test_overlap_formula_by_exact_fractions():
    x = fixture()
    matrix = csr_matrix(x)
    results = moments(matrix)
    assert np.array_equal(histogram(matrix,chunk=2),histogram(matrix))
    for row in results["laws"]:
        a = row["level"]
        v = Fraction(0)
        for data in x:
            for other in x:
                n,m,c = int(data.sum()),int(other.sum()),int(data@other)
                v += joint(n,m,c,a)-integer_tail(n,required(n,a))*integer_tail(m,required(m,a))
        assert abs(float(v)/len(x)**2-row["variance"])<1e-14


def simulate():
    x = fixture()
    rng = np.random.default_rng(535301)
    n = 262144
    draws = rng.geometric(.125,size=(n,x.shape[1]))-1
    got = draws@x.T
    results = moments(csr_matrix(x))
    report = []
    for row in results["laws"]:
        a = row["level"]
        k = np.array([required(int(m),a) for m in x.sum(axis=1)])
        freq = (got>=k).mean(axis=1)
        vari = (freq-row["mean"])**2
        diff = abs(float(np.mean(vari))-row["variance"])
        se = float(np.std(vari))/np.sqrt(n)
        assert abs(float(freq.mean())-row["mean"]) <= 5*np.sqrt(row["variance"]/n)
        assert diff<=5*se
        report.append(dict(alpha=a,repeats=n,mean=float(freq.mean()),exact_mean=row["mean"],
                           variance=float(np.mean(vari)),exact_variance=row["variance"],se=se))
    return report


def test_monte_carlo_with_repeated_and_absent_profiles():
    assert len(simulate())==2
    m = moments(csr_matrix((5,10),dtype=np.int32))
    assert m["laws"][0]["variance"]==0


def test_rank_cutoffs_include_ties():
    x = np.linspace(0,1,21)
    refs = [np.repeat(x,90),np.repeat(x,100)]
    for a in (*ALPHAS,.17,.97):
        limit = rejection_level(refs,a)
        p = np.sort(np.r_[x,limit, np.nextafter(x,1),np.nextafter(x,0)])
        assert np.array_equal(p<=limit,calibrated(p,refs)<=a)


def test_conditional_and_per_document_replacement_use_different_diagonals():
    from .explain import decompose, split
    x = fixture()
    n = x.sum(axis=1)
    take = x.copy()
    take[:,[0,2,4]] = 0
    rest = x-take
    rows = moments(csr_matrix(x))
    left = split(n,csr_matrix(take))
    right = split(n,csr_matrix(rest))
    for row in rows["laws"]:
        a = row["level"]
        result = decompose(row,left[a],right[a])
        assert all(result[f+"_fraction"]>0 for f in ("excluded","retained","mixed"))
        for visible,values in ((take,left[a]),(rest,right[a])):
            projection = counterfactual = Fraction(0)
            for i,k in enumerate(map(int,n)):
                for j,l in enumerate(map(int,n)):
                    mu = integer_tail(k,required(k,a))
                    nu = integer_tail(l,required(l,a))
                    covariance = joint(k,l,int(visible[i]@visible[j]),a)-mu*nu
                    projection += covariance
                    counterfactual += mu*(1-mu) if i==j else covariance
            assert abs(float(projection)/len(n)**2-values["projection"])<1.e-14
            assert abs(float(counterfactual)/len(n)**2-values["individual"])<1.e-14
