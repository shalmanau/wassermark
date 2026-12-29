from math import isclose, log

import pytest

from .measure import auc, dataset, relative
from .nli import summarize


def test_frozen_edits():
    data = list(dataset())
    assert len({(g, k) for g, k, *_ in data}) == len(data) == 150
    assert {g: sum(a == g and all(t == "111" for t in labels)
                   for a, *_, labels in data) for g in ("S61", "S74")}["S61"] == 20
    assert all(src != alt and all(len(t) == 3 for t in marks)
               for _, _, src, alt, marks in data)


def test_ties():
    assert auc([True, False], [9, 9]) == .5
    assert auc([True, False, False], [9, 9, 1]) == .75
    assert auc([True, True, False], [-4, -2, 0]) == 0


def test_direction_and_penalties():
    a = {"entailment": .90, "neutral": .09, "contradiction": .01}
    b = {"entailment": .95, "neutral": .02, "contradiction": .03}
    row = relative(summarize(a, b), .95, .95)
    assert row["M"] == .9 and .9 < row["H"] < .95
    assert isclose(row["D"], log(9/19))
    assert row["keep"] and not row["strict"]
    assert row == relative(summarize(b, a), .95, .95)
    c = {"entailment": .95, "neutral": 0., "contradiction": .05}
    assert not relative(summarize(b, c), .95, .95)["keep"]


def test_binary_has_no_contradiction_class():
    e = {"entailment": .99, "not_entailment": .01}
    s = summarize(e, e)
    assert s["contradiction"] is None
    assert relative(s, .99, .99)["strict"]
    with pytest.raises(ValueError):
        summarize({"neutral": .2}, e)


@pytest.mark.parametrize("folder", ["", "mini_fp", "base_fp"])
def test_summary_from_measured_scores(folder):
    import json
    from .measure import HERE, summarize

    data = json.loads((HERE / folder / "evidence.json").read_text())
    assert len(data["rows"]) == 150
    assert [(r["group"], r["key"]) for r in data["rows"]] == [(g, k) for g, k, *_ in dataset()]
    assert summarize(data) == json.loads((HERE / folder / "summary.json").read_text())
