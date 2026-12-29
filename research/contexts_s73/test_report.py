from itertools import product

import pytest

from research.contexts_s73 import report as r


def test_exact_topic_randomization():
    assert r.paired_cluster([0]*9)["p"] == 1
    same = r.paired_cluster([1]*9)
    assert same["p"] == 2/512 and same["delta"] == same["lo"] == same["hi"] == .25
    assert r.paired_cluster([-1,1]*4+[0])["p"] == 1
    with pytest.raises(ValueError):
        r.paired_cluster([0]*36)


def test_paired_cutoffs_and_mt():
    entry = dict(score=dict(measures={"split":dict(values=dict(clean=.009,replace=.0001),
                  thresholds={"0.01":.008})}), mt=dict(measures={"split":dict(values=.015)}))
    assert r.hit(entry, "split", .01, "replace", "raw")
    assert not r.hit(entry, "split", .01, "replace", "adjusted")
    assert not r.hit(entry, "split", .01, "translated", "raw")


def artificial():
    for cell, topic, arm in product(r.CELLS, range(1,10), r.ARMS):
        model, lang = cell.split("-")
        row = dict(model=model, lang=lang, id=topic, arm=arm, tokens=17, decisions=18, masked=0,
                   no_previous=1, forwards=18, capped=False, race_s=.1, sampler_s=.2, partial=False)
        good = topic <= 3 if arm == "split" else topic <= 2
        signals = {"plain":r.ARMS[1:]+("first",), "split":("split","first")}.get(arm,(arm,))
        values = {s:dict(read_ms=1,values=dict(clean=.00001,retype=.00001,replace=.0001,insert=.0001,
                             delete=.0001,worst=.004 if good else .5),
                         thresholds={"0.01":.009, "0.001":.0009})
                  for s in signals}
        entry = dict(row=row, score=dict(measures=values,nwords=topic+20),
                     both="11111",marks=["11111","11111"])
        if lang == "en":
            entry["mt"] = dict(text="test", measures={s:{"values":.03} for s in signals})
        yield entry


def test_gate_counts_without_selecting_diagnostic_reader():
    rows=list(artificial())
    res = r.aggregate(rows)
    assert res["gate"]["advance"]
    assert res["contrasts"]["adjusted_0.01_worst_full"]["delta"] == 4/36
    for v in rows:
        if v["row"]["model"] == "fast" and v["row"]["arm"] == "split":
            v["score"]["measures"]["split"]["values"]["worst"] = .9
    res = r.aggregate(rows)
    assert not res["gate"]["advance"] and not res["gate"]["conditions"]["fast"]
    assert res["gate"]["conditions"]["joint_total"]
    assert res["all"]["split"]["measures"]["first"]["adjusted"]["0.01"]["worst"]["full"] == 12
    assert res["all"]["split"]["measures"]["split"]["adjusted"]["0.01"]["worst"]["full"] == 9
    assert res["all"]["split"]["measures"]["split"]["adjusted"]["0.01"]["translated"]["n"] == 27
    with pytest.raises(ValueError):
        r.aggregate(rows[:-1])
    with pytest.raises(ValueError):
        r.aggregate(rows+[rows[0]])
