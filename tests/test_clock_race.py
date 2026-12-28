from collections import Counter
import math
from types import SimpleNamespace
import numpy as np
import pytest
from scipy.special import gammaincc

from wassermark.clock_race import Classes, ClockRace, ClockSampler
from wassermark.prose_token import VOCAB

class Tokenizer:
    tokens = ['one','TWO','Он','!',' ONE','три','ёж','еж']
    def decode(self, ids, **kwargs):
        return ' '.join(self.tokens[t] for t in ids)
    def encode(self, text, **kwargs):
        return SimpleNamespace(ids=[list(map(str.lower, self.tokens)).index(x) for x in text.split()])

obs = Classes(Tokenizer())

def race(seed=1):
    return ClockRace(obs, int(seed).to_bytes(32, 'little'))

def test_clock_retyping_and_permutation():
    assert obs.code(0)==obs.code(4)==b'one'
    assert obs.code(6)==obs.code(7)
    assert not obs.code(3) and not obs.code(VOCAB)
    r=race()
    a=r.detect('One, TWO—ёж! One')
    assert a==r.detect('Еж one two one.')
    assert a['units']==4 and a['types']==3 and a['p']!=1
    assert a['p']==gammaincc(7,a['completed']+a['following'])
    assert r.detect('! 4 ')['p']==1
    assert race(3).detect('one')!=r.detect('one')

def test_single_class_and_empty_branch():
    s=ClockSampler(race(),np.random.default_rng(42))
    for k in (1,2,3):
        assert s.draw([1,0],[0,1])==0
        assert s.counts=={b'one':k}
        assert s.residual=={b'one':s.race.event(b'one',k)}
        assert s.draw([.1],[3])==3
        assert s.counts=={b'one':k}
    c,f,l=s.race.intervals(s.counts)
    assert len(c)==3 and f==c[:1] and l==[s.residual[b'one']]

@pytest.mark.parametrize('bad',[[0,0],[-1,1],[math.inf,1],[math.nan,0],[],[[1],[2]]])
def test_bad_distribution(bad):
    with pytest.raises(ValueError):
        ClockSampler(race(),np.random.default_rng(42)).draw(bad,[0,1])

def test_conditional_probabilities_with_collisions():
    # The first and fourth visible outcomes share their clock. A winner-only
    # reset with no decrement on the loser fails this transition check.
    rng=np.random.default_rng(45)
    ids=[0,1,3,4]
    first=np.array([.18,.32,.1,.4])
    second=np.array([[.15,.45,.05,.35],[.38,.22,.3,.1],[.2,.35,.2,.25],[.52,.1,.08,.3]])
    counts=np.zeros((4,4))
    for seed in range(16000):
        s=ClockSampler(race(seed),rng)
        i=ids.index(s.draw(first,ids))
        j=ids.index(s.draw(second[i],ids))
        counts[i,j]+=1
    assert abs(counts/counts.sum()-first[:,None]*second).max()<.01

def test_invalid_inputs():
    with pytest.raises(ValueError):
        ClockRace(obs, b'short')
    with pytest.raises(ValueError):
        race().intervals(Counter({b'one':0}))
