from collections import Counter
import json
from pathlib import Path

import pytest

from . import adaptive as a
from . import adaptive_trial
from . import code as c
from . import order
from . import order_confirm
from . import panel
from . import tasks as t
from . import trial as u


def test_select_orientation():
    assert adaptive_trial.orientation_tests() == {"dropped":4512, "inserted":44100}
    assert adaptive_trial.transfer() == {"translation":40, "substitute":40, "cross_role":40}


def test_repeat_and_differing_paths():
    same = ((0,)*16,)*3
    x = a.differences(((0,)*14,(0,)*16,(0,)*18), same)
    assert [r["ways"] for r in x] == [120,1,153]
    assert [r["uncertain"] for r in x] == [True,False,True]
    assert [r["distance"] for r in x] == [2,0,2]
    assert x[1]["alternatives"] == [[]]
    # A transposition can be represented as two substitutions or as
    # one observed extra and one missing symbol.
    source = ((0,1)+(2,)*14,)*3
    seen = ((1,0)+(2,)*14,)*3
    y = a.differences(seen,source)
    assert y[0]["ways"] == 3
    assert {tuple(op["kind"] for op in z) for z in y[0]["alternatives"]} == {
        ("extra","missing"), ("missing","extra"), ("replace","replace")}


def test_bad_streams():
    tapes = ((0,)*16,)*3
    for bad in ((0,)*13, (0,)*19, (4,)*16, (1,)*16):
        with pytest.raises(c.Refusal):
            a.differences((bad,)*3,tapes)
    with pytest.raises(c.Refusal):
        a.differences(tapes,tapes[:2])
    with pytest.raises(c.Refusal):
        a.differences(tapes,((0,)*17,)*3)
    with pytest.raises(c.Refusal):
        a.public("circle "*19)


def _assert_explanations(plan, expected):
    for obs, truth, report in zip(plan.tapes,expected,a.differences(plan.tapes, expected),strict=True):
        assert report["distance"] == u.distance(obs, truth)
        assert report["ways"] == len(report["alternatives"])
        assert report["uncertain"] == (report["ways"]>1)
        for path in report["alternatives"]:
            assert len(path) == report["distance"]
            old, new = {}, {}
            for op in path:
                i,j = op["observed_at"], op["expected_at"]
                if i is not None:
                    assert i not in old and obs[i-1] == op["observed"]
                    old[i] = op["observed"]
                if j is not None:
                    assert j not in new and truth[j-1] == op["expected"]
                    new[j] = op["expected"]
            assert [v for i,v in enumerate(obs,1) if i not in old] == [
                v for j,v in enumerate(truth,1) if j not in new]


def test_demo_orders_and_differences():
    b = c.Book.demo(64391)
    raw = b"\x00colors\x00"
    expected = b.write(raw)
    for lang in ("ru", "en"):
        for text in (panel.issue(b,raw,lang), t.issue(b,raw,"trail",lang)):
            assert a.public(text) == order.public(text)
            hits = list(panel.find(text))
            for role in range(3):
                own = [h for h in hits if h.role == role]
                x,y = own[0], own[8]
                words = ("три", "зелёным", "north")
                variants = [
                    text[:x.start]+" "+text[x.end:y.start]+" "+text[y.end:],
                    text[:x.start]+(words[role]+" ")*2+text[x.start:],
                    text[:x.start]+words[(role+1)%3]+text[x.end:],
                ]
                for v in variants:
                    plan = a.public(v)
                    assert plan.price <= c.PRICE and plan.read(b) == raw
                    _assert_explanations(plan, expected)


def test_confirmed_independent_examples():
    folder = Path(__file__).parent/"replay_c"
    report = order_confirm.summary(folder/"blind")
    assert report == json.loads((folder/"confirmation.json").read_text())
    assert report["counts"]["language"] == [8,8,8]
    assert report["counts"]["old"]["joint"] == 4
    assert report["counts"]["statuses"]["joint"] == 7
    assert Counter(z["statuses"]["translation"] for z in report["rows"]) == {"correct":7,"refusal":1}

