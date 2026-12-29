import math
import numpy as np
import pytest

from research.visible_race.conditional import loss, shift
from wassermark.visible_race import compete_visible


def test_conditional_shapes():
    # Gamma(2,1) maximum over two draws has mean 2.75, by integrating its survival.
    assert shift(.5,2)==pytest.approx(.375,abs=1.e-9)
    assert shift(.5,1)==pytest.approx(.5)
    assert shift(1.,1)==0
    assert loss(1.,1)==pytest.approx(math.pi**2/6.-1.)
    # One lexical event now versus a private symbol followed by the same event.
    for q in (.01,.1,.15234,.25,.5,.75,.9,.97342,.999):
        for d in (1,2,3):
            assert q*shift(q,d)-(1-q)*loss(q,d)==pytest.approx(0.,abs=1.e-10)


def test_loser_reappears_in_another_group():
    # If C wins, its text also contains A although it did not use A in the race.
    a,b,c = ((-1,0),1),((1,0),2),((1,0),3)
    p = np.array([.3,.5,.2])
    choices = [(a,b),(c,a),()]
    rng = np.random.default_rng(55011703)
    count = 18000
    total,wins,losses = [],[],[]
    for _ in range(count):
        u = {e:rng.random() for e in (a,b,c)}
        j,_ = compete_visible(p,choices,lambda k,t:u[k,t],set(),rng)
        x = -math.log1p(-u[a])-1.
        total.append(x if a in choices[j] else 0.)
        (wins if j==0 else losses).append(x)
    assert np.mean(wins)==pytest.approx(shift(.3,2),abs=.05)
    assert np.mean(losses)==pytest.approx(-loss(.3,2),abs=.025)
    assert np.mean(total)==pytest.approx(.3*shift(.3,2)-.5*loss(.3,2),abs=.025)
