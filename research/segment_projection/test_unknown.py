"""Small independent checks for the placement game without language models."""
from decimal import Decimal as D
from fractions import Fraction as F
from itertools import permutations, product
import json
from pathlib import Path

import pytest

from .unknown import finite_score,finite_group,evaluate


def test_arbitrary_edit_exhaustive():
    # K=3 can lead to fourth external symbol. Eight equiprobable edit outcomes
    # per original. -1 denotes a mandatory loss. N=5 leaves one distractor.
    ops=((0,0,1,1,1,1,3,3),(0,0,1,1,2,2,3,-1),(2,2,2,0,0,1,3,3))
    rows=[{j:F(row.count(j),8) for j in range(4)} for row in ops]
    N=5
    predicted=[finite_score(n,N,4,rows) for n in range(N+1)]
    maps=list(permutations(range(N),4))
    values={}
    for reader in product(range(3),repeat=N):
        hits=joint=0
        for phi in maps:
            observed=[reader[w] for w in phi]+[0]
            for label in (1,2):
                valid=[i for i in range(3) if observed[i]==label]
                hits+=bool(valid)
                if valid:
                    joint+=max(sum(observed[j]==label for j in ops[i]) for i in valid)
        g1,f1=predicted[reader.count(1)]
        g2,f2=predicted[reader.count(2)]
        assert F(hits,len(maps))==g1+g2
        assert F(joint,8*len(maps))==f1+f2
        values.setdefault((reader.count(1),reader.count(2)),[]).append((hits,joint))
    assert len(values)==21
    assert all(len(set(scores))==1 for scores in values.values())


def test_complete_group_exhaustive():
    for N,r,L in [(5,2,2),(6,3,2)]:
        maps=list(permutations(range(N),r*L))
        for reader in product(range(2),repeat=N):
            successes=0
            for phi in maps:
                if any(all(reader[phi[i+j]] for j in range(r)) for i in range(0,r*L,r)):
                    successes+=1
            assert F(successes,len(maps))==finite_group(reader.count(1),N,r,L)


def test_two_point_and_fixed_budget():
    # Enumerate a rational grid of asymmetric allocations, then compare with
    # the analytic equal-positive-share optimum for r=2, including L=1 and 2.
    for L in (1,2,3,4,7,30,100):
        def f(p):
            return 1-(1-p*p)**L
        scores=[f(F(j,30)) for j in range(31)]
        for total in (1,6,9,15,23,30):
            cap=max(n*f(F(total,30*n)) for n in (1,2,3))
            for x in range(total+1):
                for y in range(total-x+1):
                    assert scores[x]+scores[y]+scores[total-x-y]<=cap


def test_directed_bounds_and_corrupt_certificate():
    data=json.loads(Path(__file__).with_name('unknown.json').read_text())
    assert evaluate(data['certificate'])==data
    q=data['results']
    assert D(q['any_Q'][1])-D(q['any_Q'][0])<D('1e-25')
    assert D(q['half_Q'][1])-D(q['half_Q'][0])<D('1e-25')
    assert D(q['half_P'][0])>=D('0.5')
    assert q['fixed_total_j']==7
    assert D(q['balanced_Q'][1])<D(q['half_Q'][0])
    with pytest.raises(AssertionError):
        evaluate(dict(data['certificate'],star='0.5'))
    with pytest.raises(AssertionError):
        evaluate(dict(data['certificate'],s='1'))


def test_equal_positive_shares_do_not_extend_to_all_r():
    def f(p):
        return 1-(1-p**4)**12
    assert f(F(49,100))+f(F(51,100))>2*f(F(1,2))>f(F(1))
