from functools import lru_cache
import os

import numpy as np
import pytest

from wassermark.lexical_pivot import M, Lexicon, WEIGHTS
from wassermark.pivot_sampling import Projection
from wassermark.prose_generate import vocabulary
from wassermark.word_tracks import TrackReader

from .batch import ALPHAS, required
from .null import make, TEXTS
from .replay import old_paths, Posterior, Legacy, integers


@pytest.fixture(scope="module")
def lexical():
    if not os.environ.get("WM_TOKENIZER"):
        pytest.skip("Set WM_TOKENIZER")
    return Lexicon(vocabulary(os.environ["WM_TOKENIZER"]))


def test_background_and_reused_time():
    a,b,c = (("term",(k,)) for k in range(3))
    events = [a,b,a,None]
    weights = [.1,.4,.2,.3]
    obj = Posterior({a,b,c})
    obj.visit(0,events,weights,3)
    obj.visit(1,events,weights,0)
    obj.visit(2,events,weights,2)
    obj.visit(3,[c,b,None],[.6,.1,.3],0)
    assert obj.won=={a,c}
    times = np.array([[.4],[.9],[1.],[.2]])
    noise = {a:np.array([.15]),b:np.array([.17]),c:np.array([.1])}
    full = obj.simulate(times,noise,reuse=True)
    retire = obj.simulate(times,noise,reuse=False)
    assert np.allclose([full[a],full[b],full[c]],integers(np.array([[.39],[1.11],[.12]])),atol=2,rtol=0)
    assert np.allclose([retire[a],retire[b],retire[c]],integers(np.array([[.27],[.33],[.12]])),atol=2,rtol=0)


def test_control_unopened_and_repeated():
    obj = Legacy()
    codes = [4,5,None,4]
    p = [.1,.3,.2,.4]
    obj.visit(0,1,codes,p,2)
    assert not obj.tape
    obj.visit(1,1,codes,p,3)
    obj.visit(2,1,codes,p,1)
    i,m,winner = obj.tape[1]
    assert i==1 and winner==4 and m==pytest.approx({4:.625,5:.375})


def test_matrix_agrees_on_keyed_edits(lexical):
    rng = np.random.default_rng(501037)
    for s in (*TEXTS,"на я на я под я под я","one two"):
        for weights in WEIGHTS.values():
            make(lexical,s,weights,24,rng,actual=True)


def test_vector_rim1_against_original(lexical):
    rng = np.random.default_rng(501043)
    reader = TrackReader(Projection(lexical.tok).track,mode="rim1",scale=3)
    n = 48
    for s in (*TEXTS,"мы мы мы я мы мы он вы мы","что что кто как кто куда что где никто когда куда",
              "one two","one two three four five six seven eight","x " * 22, "море поле и вклады новая роль лето бремя задумано капуста"*7):
        count,rows = reader.rows(s)
        @lru_cache(maxsize=None)
        def keyed(addr,token):
            return rng.integers(0,23,size=n)
        batch = old_paths(rows,count,keyed,n)
        for i in range(n):
            reader.point = lambda r,shift,d,x: int(keyed((r.head,r.k+shift,d),x)[i])
            proof = reader.certify(s)
            vals = [proof.clean,proof.deletion,proof.substitution,proof.insertion,proof.worst]
            assert np.array_equal(batch[:,:,i],np.asarray(vals)[None,:]<=np.array(ALPHAS)[:,None])


def test_small_point_thresholds():
    assert required(1,.01)==35 and required(1,.001)==52
    assert np.array_equal(integers(np.array([0.,1.e5])),np.array([M-1,0]))
