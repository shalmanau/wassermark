"""Small independent checks for the S46 research reader."""

import itertools
from math import exp
import os

import numpy as np
import pytest
from scipy.special import gammaincc

from research.diffusion_s46.payload import Difference
from research.diffusion_s46.reader import contrast_tail, evaluate, layout
from research.diffusion_s46.train import forecast, learn, tokenizer
from wassermark.walsh_clock import WEIGHTS
from wassermark.word_tracks import TrackReader
from wassermark.word_track_race import TrackRace


def test_difference_gamma():
    points = np.array([-3., -.3, 0., 1., 16.])
    # Difference of two unit-rate exponentials has a centered Laplace law.
    want = np.where(points >= 0, np.exp(-points)/2, 1.-np.exp(points)/2)
    np.testing.assert_allclose(contrast_tail(1,1,points), want)
    np.testing.assert_allclose(contrast_tail(1,0,points),np.minimum(1.,np.exp(-points)))
    np.testing.assert_allclose(contrast_tail(0,0,points),points<=0)
    # Integrate the conditional gamma tail against Exp(1) analytically.
    assert contrast_tail(2,1,2.) == pytest.approx((.75+1.)*exp(-2.))
    assert contrast_tail(0,1,-1.) == pytest.approx(1.-exp(-1.))


def test_difference_weights():
    law = Difference()
    for k,j in [(0,0),(0,1),(1,0),(1,1),(2,1),(1,2)]:
        vals = np.array([sum(v[:k])-sum(v[k:]) for v in itertools.product(WEIGHTS,repeat=k+j)])
        for cutoff in (-80,-33,-2,-1,0,1,5,11,45,65,66,67,140):
            assert law.sf(k,j,cutoff) == np.mean(vals >= cutoff)


def test_forecast_does_not_peek():
    table = {"a":[9,[[1,8]]],"b a":[8,[[4,4],[8,3]]]}
    assert forecast(table, ["a","b"], 1)==forecast(table,["a"],1)==(((1,8/13),),1)
    assert forecast(table,["b","a","a"],2) == (((4,4/12),(8,3/12)),None)
    assert forecast(table,["a"],0) == ((),None)


@pytest.mark.skipif("WM_TOKENIZER" not in os.environ, reason="external Qwen tokenizer")
def test_lexical_projection():
    tok = tokenizer(os.environ["WM_TOKENIZER"])
    race = TrackRace(tok,bytes(32))
    reader = TrackReader(race,mode="rim1")
    training = ["a school fish"]*8 + ["the school of"]*10
    table = learn(training,tok)
    # No transition from the end of one record to the start of the next.
    assert "fish" not in table and "of" not in table
    text = "А что же, the school of fish is a school of unusual fish."
    x = layout(race,table,text)
    assert x.correct >= 1 and len(x.negatives) >= 1
    assert len(x.cells) == len(set(x.cells))
    u = np.array([race.uniform(a,t) for a,t in x.cells])
    row = evaluate(x,u[:,None])[0]
    assert row[0] == reader.detect(text)
    assert row[1] == pytest.approx(gammaincc(x.n,-np.log1p(-u[:x.n]).sum()))
    assert np.all((row>=0.) & (row<=1.))


def test_conditional_joint_lottery():
    from research.diffusion_s46.trace import Race, conditional
    rng = np.random.default_rng(887)
    n = 16000
    trial = Race(7,12,{4:.1,12:.2,32:.7})
    e = conditional(rng,trial,[4,12,32,55],n)
    times = np.stack([e[4]/.1,e[12]/.2,e[32]/.7])
    assert np.all(np.argmin(times,axis=0)==1)
    residual = np.stack([times[1],e[4]-.1*times[1],e[32]-.7*times[1],e[55]])
    np.testing.assert_allclose(residual.mean(1),1.,atol=.04)
    np.testing.assert_allclose(np.corrcoef(residual),np.eye(4),atol=.04)


def test_conditional_gates():
    from research.diffusion_s46.trace import Step, project
    def trial(i,j,opened=True):
        return Step(i,opened,np.array([.3,.3,.2,.2]),j,[70,71,72,73],1,.3)
    steps = [trial(0,0),trial(2,2,False),trial(1,2),trial(3,3),trial(4,1)]
    def projector(ids,tokens):
        return ((1,0) if len(ids)<4 else (2,1)),([None,3,3,5] if len(ids)<4 else [None,3,3,3])
    used, counters = project(steps,[70,72,72,73,71],projector)
    assert counters["spent"] == counters["hidden"] == counters["invisible"] == counters["single"] == 1
    assert used[(1,0)].target == 3 and used[(1,0)].probs == pytest.approx({3:5/7,5:2/7})


def test_trace_order(tmp_path):
    from research.diffusion_s46.trace import END, steps
    path = tmp_path/"a.npz"
    ids = np.tile(np.arange(64),(4,1))
    ids[-1,0] = END
    data = dict(slot=[0,2,1,3],ids=ids,chosen=[0,0,0,END],
                logits=np.tile(-np.arange(64)*100.,(4,1)),
                forward=np.array([1,1,2,3]),confidence=np.ones(4),
                open=[True,False,True,True])
    answer = dict(model="fast",seed=144,decisions=4,tokens=3,ids=[0]*3,capped=False)
    np.savez(path,**data)
    assert [s.slot for s in steps(path,answer)] == [0,2,1,3]
    data["open"][1] = True
    np.savez(path,**data)
    with pytest.raises(ValueError,match="visibility"):
        steps(path,answer)


@pytest.mark.skipif("WM_TOKENIZER" not in os.environ, reason="external Qwen tokenizer")
def test_coupled_prefix():
    from research.diffusion_s46.trace import Race, compare, draw
    race = TrackRace(tokenizer(os.environ["WM_TOKENIZER"]),bytes(32))
    text = "Some animals move in groups and find food with other animals."
    sample = layout(race,{},text)
    used = {a:Race(i,t,{t:.5,t+1:.5}) for i,(a,t) in enumerate(sample.cells)}
    states = draw(sample,used,np.random.default_rng(9177),64)
    short = layout(race,{},text,9)
    result = compare(short,sample,states)
    assert result["aligned"]==7 and result["known_bits"]==pytest.approx(7)
    assert result["counts"]["known_full"] == [64,0]
    assert result["counts"]["exp"] == result["counts"]["known_exp"]


def test_joint_clock_inverse():
    from research.diffusion_s46.bridge import split, clock
    t = np.geomspace(.00001,17.,200)
    v = np.linspace(.001,.999,len(t))
    x,y = split(t,v)
    np.testing.assert_allclose([clock(pair) for pair in zip(x,y)],t,rtol=2e-9,atol=2e-14)


def test_pair_conflicts_are_shadowed():
    from research.diffusion_s46.bridge import Window, plan
    # (2,1) occurs as the left edge of head 1 and right edge of head 2.
    window = Window([1,2],2,1,True,{0,1})
    joint = plan(window,[.2,.8],set(),"F4")
    assert joint.pairs=={1:((1,1),),2:((2,2),)}
    partial = Window([3,5],None,1,False,{0,1})
    assert not plan(partial,[.2,.8],set(),"F1").pairs
    assert plan(partial,[.2,.8],set(),"F2").pairs=={3:((3,1),),5:((5,1),)}


def test_conditional_reuse_charges():
    from research.diffusion_s46.bridge import Window, plan
    from research.diffusion_s46.bridge_replay import restore
    source = Window([1,2],7,None,True,set())
    a = plan(source,[.4,.6],set(),"F4")
    b = plan(Window([1,3],7,None,True,set()),[.3,.7],a.retire(2,"F4"),"F4")
    clocks, info = restore([(7,1),(7,2),(7,3)],[(0,2,a),(1,1,b)],"F4",
                            np.array([[.5],[1.]]),np.ones((3,1)),np.random.default_rng(42))
    np.testing.assert_allclose(clocks[:,0],[.5,.3,1.7])
    assert info==dict(loaded=2,reclaimed=1,won=2)


class _Tiny:
    @staticmethod
    def decode(ids,**kwargs):
        return "".join(" "+chr(97+i) for i in ids)

    @staticmethod
    def encode(raw,**kwargs):
        from types import SimpleNamespace
        return SimpleNamespace(ids=[ord(w)-97 for w in raw.strip().split()])


def test_writer_marginal_frequencies():
    """Previously losing single edge, then a late fill between two existing neighbors."""
    from research.diffusion_s46.bridge import Field, Writer
    field = Field(_Tiny(),bytes(32))
    rng = np.random.default_rng(915)
    outcomes = np.empty((4000,3),int)
    for i in range(len(outcomes)):
        field.key = rng.bytes(32)
        writer = Writer(field, i)
        writer.seen[0] = 0
        outcomes[i,0] = writer.choose(1,[1,2],[.4,.6])==1
        writer.seen[2] = 0
        outcomes[i,1] = writer.choose(3,[1,3],[.3,.7])==1
        writer.seen[5] = 5
        outcomes[i,2] = writer.choose(4,[7,8],[.45,.55])==7
    np.testing.assert_allclose(outcomes.mean(0),[.4,.3,.45],atol=.04)
    assert np.mean(outcomes[outcomes[:,0]==0,1]) == pytest.approx(.3,abs=.04)


def test_loser_mixture_quantile():
    from scipy.integrate import quad
    from scipy.special import gammaln
    from research.diffusion_s46.loser import cutoff, survival
    for s in (.05,2.,4.,8.,16.):
        assert survival(1,1,.5,s) == pytest.approx(2*exp(-s)-exp(-2*s),abs=1e-14)
    n,k,eta = 7,3,.125
    for alpha in (.01,.001):
        c = cutoff(n,k,eta,alpha)
        # One-dimensional integration over the original exponential sum.
        expected = gammaincc(n,c) + quad(lambda u:
            np.exp(-u-gammaln(n))*u**(n-1)*gammaincc(k,(c-u)/eta),0.,c)[0]
        assert expected==pytest.approx(alpha,abs=1e-12)


def test_loser_lower_bound():
    from research.diffusion_s46.loser import lower_bound
    assert lower_bound([],30.)==0.
    assert lower_bound([.1,.1,.1],3.)==pytest.approx(-.3*np.log1p(-np.exp(-1.)))
    assert lower_bound([.25],300.)==pytest.approx(.25*np.exp(-300.),rel=1e-8,abs=1e-200)


def test_loser_contrast_never_aliases_mirror():
    from types import SimpleNamespace
    from research.diffusion_s46.loser import choices
    # The forecast points to the other row's target. Context still differs.
    x = SimpleNamespace(n=2,cells=[((1,0,0),2),((2,0,0),1),((1,0,0),1),((2,0,0),2)])
    assert choices(x)=={(1,0,0):2,(2,0,0):3}
    x.cells[-1] = x.cells[0]
    with pytest.raises(ValueError):
        choices(x)


def test_terminal_policy():
    from research.diffusion_s46.joint_replay import required
    for a in range(10):
        for m in range(a+1):
            for k in range(15):
                clean, robust = required(a,m,k)
                assert min(clean,robust)<=0
                for z in range(17):
                    assert (clean>=0 and z>=clean) == (a+z>=k)
                    assert (robust>=0 and z>=robust) == (a+z-max(m,z)>=k)


def test_conditional_s15_counterexample():
    from fractions import Fraction
    from research.diffusion_s46.joint import exact_plan, previous
    q = np.array([.6,.4])
    old = previous(q,.5)
    plan = exact_plan([3,2],Fraction(1,2))
    new = np.array(list(map(float,plan.success)))
    base = 1.-.5**(1./q)
    assert old[1]/q[1] == pytest.approx(.8125)
    assert old[1]/q[1] < base[1] < new[1]/q[1]
    assert np.all(new/q >= base-1.e-14)
    assert old.sum()==pytest.approx(.75) and sum(plan.success)==Fraction(3,4)
    head = exact_plan([3,2],Fraction(1,2),[False,True])
    assert head.success==(0,Fraction(2,5))


def test_joint_sparse_support():
    from fractions import Fraction
    from research.diffusion_s46.joint import exact_plan,success
    for beta in (0,1,Fraction(1,2**52),1-Fraction(1,2**52),Fraction(3,7)):
        for mask in ([True]*4,[True,False,True,True],[False]*4):
            q = [1000,0,1,1]
            plan = exact_plan(q,beta,mask)
            plan.audit()
            np.testing.assert_allclose(success(q,float(beta),mask),list(map(float,plan.success)),atol=1.e-13)
    with pytest.raises(ValueError):
        exact_plan([0,0],.5)


def test_joint_writer_private_gate():
    from random import Random
    from research.diffusion_s46.joint_writer import controlled
    from types import SimpleNamespace
    rng = Random(21)
    # No valid competing class. A caller may still retry the row.
    used = set()
    j=controlled([0.,.5,.5],[None,7,7],(13,1,0),None,used,4,rng,heads_only=True)
    assert j in (1,2) and not used
    race = SimpleNamespace(starts=lambda x:True,uniform=lambda a,x:.95 if x==7 else .1)
    j=controlled([.6,.2,.2],[5,7,7],(13,1,0),race,used,5,rng,heads_only=True)
    assert j in (0,1,2) and (13,1,0) in used
    with pytest.raises(ValueError):
        controlled([.6,.2,.2],[5,7,7],(13,1,0),race,used,5,rng,heads_only=True)
