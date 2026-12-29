"""Recompute the finite controls and all decisions from published integer scores."""
from itertools import product

import pytest

from research.limited_s72 import clauses as c
from research.limited_s72.measure import gate, summarize
from research.limited_s72.study import HERE, inputs, jobs, json_read, packets


def test_order_independence_and_inverse():
    task = list(jobs())
    rows = json_read(HERE/"controls.json")
    for item in task:
        facts = inputs(item)
        slots = c.make(facts)
        assert slots==c.make(tuple(reversed(facts)))
        assert c.ordinary(facts,True)==rows[f"B0-{item['id']}"]["text"]
        assert c.ordinary(facts)==rows[f"B1-{item['id']}"]["text"]
        text = c.emit(slots,c.select(slots))
        assert rows[f"B2-{item['id']}"]["text"]==text
        assert set(c.recover(text, slots))==set(facts)
        with pytest.raises(ValueError):
            c.recover(text.replace("1961", "1962"), slots)
        with pytest.raises(ValueError):
            c.recover(text + " More.", slots)
        for path in product(*(range(len(s.choices)) for s in slots)):
            assert set(c.recover(c.emit(slots,path),slots))==set(facts)


def test_overlapping_joins_and_role_constraints():
    slots = (c.junction(5,6), c.junction(6,7))
    with pytest.raises(ValueError):
        c.emit(slots,(2,2))
    values = [[0,0,4,0],[0,0,7,0]]
    assert c.select(slots,values)==(0,2)
    assert c.junction(16,17).choices==(". Two weeks into the job Johnson",)
    assert c.junction(39,40).choices==(". Johnson",)
    assert not c.can_join(9,11)
    assert not c.can_join(21,22)
    with pytest.raises(ValueError):
        c.order(c.DATA["extra"][:8])


def test_summary_from_locked_observations():
    rows = json_read(HERE/"controls.json")
    quality = json_read(HERE/"judges.json")
    for judge, g in quality.items():
        pack = packets(rows,judge)
        assert set(pack)==set(g["ratings"])
        assert all(g["ratings"][k]["id"]==v["id"] for k,v in pack.items())
    summary = summarize(rows,json_read(HERE/"observations.json"),quality,jobs())
    assert summary==json_read(HERE/"summary.json")
    assert all(gate(summary).values())
    assert [sum(p>=2 for p in summary[a]["passes"]) for a in ("B0","B2")]==[2,6]
    assert summary["B2"]["cosine"]["100/exact/clean"]["refused"]==1
