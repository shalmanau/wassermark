"""Public regression checks that use only anonymous S78 records."""
from collections import Counter
import json
from pathlib import Path
from statistics import median

from research.rewrite_s78.audit import summarize


HERE = Path(__file__).parent


def report(name):
    raw = (HERE / name).read_text()
    assert raw.isascii()
    rows = json.loads(raw)
    forbidden = {"src", "alt", "note", "text", "word", "sentences", "prompt"}
    stack = [rows]
    while stack:
        field = stack.pop()
        if isinstance(field, dict):
            assert not (field.keys() & forbidden)
            stack.extend(field.values())
        elif isinstance(field, list):
            stack.extend(field)
        elif isinstance(field, str):
            assert not any(c.isspace() for c in field)
    return rows


def test_primary_choices_and_critics():
    base = report("summary.json")
    data = report("diagnostics.json")
    docs = base["docs"]
    assert sum(r["whitespace_words"] for r in docs) == 854
    assert sum(r["n_sentences"] for r in docs) == 63
    assert len(base["selected"]) == 32
    assert set(Counter(r["doc"] for r in base["selected"]).values()) == {4}
    grades = {int(k): v for k,v in base["ratings"].items()}
    assert len(grades) == 37
    assert summarize(base["selected"], grades) == base["quality"]
    for arm in ("P", "G"):
        assert base["quality"][arm] == dict(sample=32, admitted=32,
                                            good=1, criteria=[3,25,8])
        assert base["quality"][arm+"N"]["admitted"] == 0
    assert not base["gate"]
    for name in ("mini", "base"):
        stats = data[name]
        assert stats["P"]["n"] + stats["G"]["n"] - stats["overlap"] == stats["single"]["n"]
        assert stats["times"]["overflow"] == 0
        assert stats["single"]["n"] + stats["double"]["n"] == stats["times"]["n"] == 1631
        for key in ("single", "double", "all_self"):
            assert stats[key]["ok"] == 0
            assert stats[key]["entailment"][-1] < .90
        for arm in ("P", "G"):
            sites = base[name][arm]["docs"].values()
            assert sum(x["sites"] for x in sites) == 494
            assert sum(x["alternatives"] for x in sites) == stats[arm]["n"]
            assert all(x["bits_one"] <= x["bits_two"] <= x["bits_any"] for x in sites)
            assert median(x["bits_any"] for x in sites) == base[name][arm]["median_bits"]


def test_complete_union():
    base = report("summary.json")
    pool = report("pool.json")
    assert pool["early"] == base["ratings"]
    assert len(pool["supplement"]) == 62
    assert pool["early"].keys().isdisjoint(pool["supplement"])
    totals = Counter(x["grade"] for x in (pool["early"] | pool["supplement"]).values())
    union = pool["by_mode"]["all"]
    assert totals == union["grades"]
    assert sum(totals.values()) == sum(r["choices"] for r in union["data"]) == 99
    assert sum(r["good"] > 0 for r in union["data"]) == union["sites_ok"] == 1
    assert sum(r["factual"] > 0 for r in union["data"]) == union["sites_meaning"] == 3
    assert median(union["bits"].values()) == 0
    assert not pool["approved"]
