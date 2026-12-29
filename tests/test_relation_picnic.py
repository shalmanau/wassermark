"""S19b. A fixed paired exercise and a selector independent of the key."""

import pytest

from research.relation_picnic.tasks import cases
from wassermark.relation_picnic import JointGame, choose, joint_cost, recode
from wassermark.relation_payload import structural_cost


@pytest.mark.parametrize("pilot",[True,False])
def test_equal_graphs_and_shared_reader(pilot):
    rows = cases(pilot)
    for old,new in zip(rows[::2],rows[1::2],strict=True):
        assert old["theme"]=="concert" and new["theme"]=="picnic"
        assert old["graph"]==new["graph"] and old["data"]==new["data"]
        assert old["solution"]==new["solution"]
        game = JointGame(old["seed"])
        for task in (old,new):
            theme,chosen = choose(task["text"])
            assert theme==task["theme"]
            got = game.decode(task["text"])
            assert got.detected and got.data==task["data"]
            assert joint_cost(task["text"])==structural_cost(chosen)>=got.p
            assert game.decode(task["text"],soft=True)==got


@pytest.mark.parametrize("n",(8,10))
def test_preserving_label_width_and_ignoring_isolated_other_theme(n):
    game = JointGame(6554)
    for plain in (None,b"\0",b"\0hi\0","ка"):
        for theme,extra in (("picnic","The bear plays a violin."),("concert","The wolf had an apple.")):
            text = game.encode(plain,animals=n,theme=theme)
            assert choose(text+" "+extra)[0]==theme
            res = game.decode(text+" "+extra)
            assert res.detected
            assert res.data==(plain.encode() if isinstance(plain,str) else plain)
    with pytest.raises(ValueError):
        game.encode("example",animals=n,theme="unknown")


def test_tied_domains_abstain_without_cost():
    text = "The bear plays the guitar. The rabbit holds a candle."
    assert choose(text)==(None,None)
    assert joint_cost(text)==0.
    assert not JointGame(5).decode(text).detected
    assert recode("С зонтом Anna играет на скрипке.")=="с guitar anna играет на zzplain."
