from collections import Counter
import json

import pytest

from research.proofreading.blind import HERE, NAMES, roles, sequence, transform
from research.proofreading.score import distance, summary, transitions


def test_disjoint_people_and_review_packets():
    for i in range(12):
        assert len(set(roles(i))) == 3
    for stage in ("edit", "review"):
        seen = Counter(p for name in NAMES for p in sequence(name, stage))
        assert len(seen) == 48 and set(seen.values()) == {1}


def test_ordered_replacements():
    assert transform("abc", []) == "abc"
    assert transform("abc", [["ab", "d"], ["dc", "x"]]) == "x"
    for pair in [[["a", ""]], [["q", "r"]], [["aaa", " "]]]:
        with pytest.raises(ValueError):
            transform("aaa", pair)


@pytest.mark.parametrize("a,b,goal", [("", "", 0), ("a b c", "", 3),
                                     ("a b c", "c b a", 2), ("a b", "a c b", 1),
                                     ("ель несла", "ель росла", 1)])
def test_word_distances(a, b, goal):
    assert distance(a.split(), b.split()) == distance(b.split(), a.split()) == goal


def test_preregistered_primary_is_unconditional():
    result = json.loads((HERE / "results.json").read_bytes())
    summary_inputs = result["records"]
    assert summary(summary_inputs) == result["summary"]
    s = result["summary"]
    assert s["gate"] == "fail"
    assert s["total"]["changed"]["quality"]["n"] == 48
    assert s["tracks"]["all"]["rim1"]["nominal"]["0.01"]["transitions"] == transitions(
        [(False, False)] * 3 + [(True, True)] * 3 + [(True, False)] * 6
    )
