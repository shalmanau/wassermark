"""Small exhaustive oracles for the path polynomial and the exact e-value."""
from itertools import combinations, permutations
import math
import numpy as np
import pytest
from scipy.special import logsumexp

from wassermark.assignment import (Plan, assign_items, calibrated_pvalue, detect_items,
    diagonal_pvalue, e_to_p, evidence_log, matching_logs, monotone_logs, null_table,
    reassignment_pvalue, slot_key, slot_scores, transform)


def oracle(w, k, monotone):
    all_terms = []
    m, n = w.shape
    for rows in combinations(range(m), k):
        for subset in combinations(range(n), k):
            for cols in ([subset] if monotone else permutations(subset)):
                all_terms.append(sum(w[i,j] for i,j in zip(rows, cols)))
    return logsumexp(all_terms)


@pytest.mark.parametrize("m,n", [(m,n) for m in range(1,6) for n in range(1,6)])
def test_oracles(m,n):
    w = np.random.default_rng(m*20+n).normal(size=(m,n))
    for f, mono in [(monotone_logs,True), (matching_logs,False)]:
        expected = [oracle(w,k,mono) for k in range(min(m,n)+1)]
        assert np.allclose(f(w), expected, atol=1e-10, rtol=0)


@pytest.mark.parametrize("m,n", [(3,4), (5,4), (4,4)])
def test_conditional_e_is_one_on_average(m,n):
    s = np.random.default_rng(2027).normal(size=(m,n))
    for plan in [Plan(), Plan(3.,0), Plan(.6,3,.6)]:
        e = [np.exp(evidence_log(s[:,p], plan, conditional=True)) for p in permutations(range(n))]
        assert np.mean(e) == pytest.approx(1,abs=1e-10)
    assert np.exp(evidence_log(np.ones((m,n)),conditional=True)) == pytest.approx(1)


def test_log_space():
    s = np.asarray([[990.,-100.,1400.],[50.,-1200.,500.]])
    for f, mono in [(monotone_logs,True), (matching_logs,False)]:
        assert np.allclose(f(s), [oracle(s,k,mono) for k in range(3)])
    assert np.isfinite(evidence_log(s,conditional=True))


def test_batched():
    scores = np.random.default_rng(321).normal(size=(4,7,10))
    assert np.allclose(evidence_log(scores), [evidence_log(s) for s in scores])


def test_null_transform_and_equivariance():
    x = np.random.default_rng(10).normal(size=(12,32))
    key = slot_key(77,12,32)
    b = transform(x)
    assert np.allclose(b@b.T, (np.eye(12)-1/12)/(1-1/12), atol=1e-11)
    assert np.array_equal(assign_items(x,key[::-1]), assign_items(x,key)[::-1])
    for whiten in (False,True):
        order = assign_items(x,key,whiten=whiten)
        assert sorted(order) == list(range(12))
        assert np.allclose(x[order],x[::-1][assign_items(x[::-1],key,whiten=whiten)])
        s = slot_scores(x[order],key,whiten=whiten)
        assert reassignment_pvalue(s) == pytest.approx(1 / math.factorial(12))
        assert 0 < diagonal_pvalue(s) <= 1
        assert np.allclose(np.sort(s,axis=0), np.sort(slot_scores(x,key,whiten=whiten),axis=0))
        assert detect_items(x[order],key,whiten=whiten).valid
        assert detect_items(x[order][2:],key,whiten=whiten,mode="conditional").valid


def test_abstain_without_erasing_items():
    x = np.ones((4,12))
    key = slot_key(5,4,12)
    assert assign_items(x,key) is None
    d = detect_items(x,key)
    assert not d.valid and d.pvalue == 1
    assert transform(np.zeros((3,4))) is None
    assert reassignment_pvalue(np.ones((2,3))) == 1
    assert assign_items(np.eye(4,12),np.ones((4,12))) is None


def test_null_tables_including_raw():
    rng = np.random.default_rng(502)
    x = rng.normal(size=(6,32))
    key = slot_key(15,8,32)
    ref = null_table(6,8,draws=500,chunk=256)
    assert np.array_equal(ref, null_table(6,8,draws=500,chunk=19))
    assert np.isfinite(null_table(6,8,draws=20,raw_rows=transform(x,whiten=False))).all()
    assert calibrated_pvalue(ref[-1],ref) == pytest.approx(2/501)
    assert calibrated_pvalue(100,ref) == pytest.approx(1/501)
    assert detect_items(x,key,mode="simulated",reference=ref).valid
    assert e_to_p(-2) == 1


@pytest.mark.parametrize("call", [
    lambda: calibrated_pvalue(-1,[2,1]),
    lambda: calibrated_pvalue(np.nan,[1]),
    lambda: assign_items(np.eye(4),np.eye(3)),
    lambda: monotone_logs(np.zeros((0,2))),
    lambda: matching_logs(np.zeros((17,17))),
    lambda: transform([[0,np.inf],[1,1]]),
    lambda: evidence_log(np.eye(3),Plan(-1)),
    lambda: detect_items(np.eye(2),np.eye(2),mode="simulated"),
    lambda: null_table(1,3),
])
def test_bad_calls(call):
    with pytest.raises(ValueError):
        call()
