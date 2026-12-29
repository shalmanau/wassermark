"""Public grouping replay and finite checks of the changed-address inequality."""
from __future__ import annotations

from itertools import product
import json

import numpy as np

from research.fact_grouping.geometry import pvalue
from research.fact_grouping.live_blind import HERE
from research.fact_grouping.live_measure import resize
from research.fact_grouping.live_paths import sources
from research.fact_grouping.variable import ceiling, grid, keys, sample
from research.fact_grouping.variable_mt import admitted
from research.fact_grouping.run import TRIALS, lengths


def test_fixed_lattice_is_in_complete_grid():
    old=json.loads((HERE/'live_mt.json').read_text())['translations']
    extra=json.loads((HERE/'variable_more.json').read_text())['translations']
    assert len(set(old) & set(extra)) == 0
    mt=old | extra
    documents=admitted()
    for doc,info,chains,_ in sources():
        m,edges=documents[doc]
        full=grid(m,edges)
        translated=grid(m,edges,mt)
        assert sorted(full) == sorted(translated)
        for n in full:
            np.testing.assert_array_equal(full[n][0],translated[n][0])
        s,d=translated[info['n']]
        np.testing.assert_array_equal(s,lengths(chains)[0])
        np.testing.assert_array_equal(d,lengths([[mt[p] for p in row] for row in chains])[0])
        cap=ceiling(translated,.01)
        assert cap['paths'] == {3:167,15:75}[doc]
        assert 0 < cap['independent'] <= cap['shared'] <= 1
        assert cap['independent_erasure'] <= .02


def test_local_nominees_and_transfer_to_shorter_key():
    lattice = {5:(np.array([[22,57,38,51,33],[61,34,21,64,78]]),None),
               6:(np.array([[32,51,81,18,37,44]]),None)}
    for shared in (False,True):
        raw=keys(1,2,shared)
        if shared:
            np.testing.assert_array_equal(raw[5],resize(raw[6],5))
        result=sample(lattice,raw,.05)
        # Re-evaluate the maximum attainable clean hit without using writer distances.
        expected = np.zeros(TRIALS,bool)
        for n,(s,_) in lattice.items():
            direct = [any(pvalue(z,g)<=.05 for z in s) for g in raw[n]]
            assert result['at_size'][n] == sum(direct)
            expected |= direct
        assert result['en']==int(expected.sum())
        assert result['erased_all']<=result['erased_avg']<=result['en']
        assert sum(result['selected'].values()) == TRIALS
    assert sample({},raw,.05)['issued']==0


def test_bound_for_arbitrary_local_priorities_and_targets():
    # Exhaustive probability over the keys for each small, non-identical rule.
    # The fresh target key must equal the symbol chosen solely by the winner.
    rng=np.random.default_rng(51034)
    for d in (3,4,5):
        h=4
        assignments=np.array(list(product(range(d),repeat=h)))
        index=np.arange(h)[None,:]
        for j in range(50):
            active=rng.integers(0,2,size=(h,d)).astype(bool)
            priorities=rng.integers(0,4,size=(h,d))  # ties by address
            targets=rng.integers(0,h,size=(h,d))  # include edits leaving index unchanged
            symbols=rng.integers(0,d,size=(h,d))
            rank=np.where(active,priorities,-1)[index,assignments]
            accepted=rank.max(axis=1)>=0
            winner=rank.argmax(axis=1)
            key=assignments[np.arange(len(winner)),winner]
            target=targets[winner,key]
            read=assignments[np.arange(len(winner)),target]==symbols[winner,key]
            changed=target!=winner
            # Integer form for alpha=1/d, so this check has no sampling error.
            assert d*d*sum(read&changed&accepted) <= (2*d-1)*sum(accepted)


def test_sharpness_even_for_single_last_sentence_deletion():
    for d in (2,3,7,10):
        hits=0
        for g4,g5,g6 in product(range(d),repeat=3):
            scores={5:2 if g5 else 0,6:1}
            n=max(scores,key=scores.get)
            text=[0]*(n-1)+[{5:g5,6:g6}[n]]
            assert text[-1] == {5:g5,6:g6}[n]
            after=text[:-1]
            hits+=int(after[-1]=={4:g4,5:g5}[len(after)])
        assert hits == d*(2*d-1)


def test_fixed_success_sharpness_discrete_grid():
    # alpha=k/d, 1-P=(z/d)^2. Integer multiples below k use a=k,b=z²/k.
    d,k=12,4
    for z in (0,2,4,5,7,10,12):
        a=max(k,z)
        assert not z*z % a
        b=z*z//a
        q=p=0
        for g4,g5,g6 in product(range(1,d+1),repeat=3):
            if g5>a:
                p+=1
                q+=int(g4<=k)
            elif g6>b:
                p+=1
                q+=int(g5<=k)
        assert p==d*(d*d-z*z)
        limit=2*k*(d-z) if z>=k else 2*k*d-k*k-z*z
        assert q==d*limit
