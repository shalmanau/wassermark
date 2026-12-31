"""Balanced writer comparisons and reconstruction of anonymized reviews."""

import random

from research.meaning_native.panels import split_peers, render
from research.meaning_native.outcomes import assess, compare


def test_paired_coverage_is_symmetric_and_decisions_are_directional():
    versions = {"local": set(range(31)), "comparison": set(range(6, 40))}
    left, right = split_peers(versions, random.Random(12))
    double = set(left) & set(right)
    assert len({did for _, did in double}) == 10
    for arm, ids in versions.items():
        assert {k for a, k in left + right if a == arm} == ids
    for i in versions["local"] & versions["comparison"]:
        for reviewer in [left, right]:
            assert (("local", i) in reviewer) or (("comparison", i) in reviewer)
            if ("local", i) not in double:
                assert (("local", i) in reviewer) != (("comparison", i) in reviewer)
            else:
                assert ("comparison", i) in double
    _, _, groups = render("Окно выходит в сад.", "В сад выходит окно.")
    vote = dict(reviewed=True, meaning=[], a_major=[], a_minor=[1], b_major=[1], b_minor=[])
    assert assess(vote, "A", groups)["passable"] and not assess(vote, "A", groups)["clean"]
    assert not assess(vote, "B", groups)["passable"]
    vote["meaning"] = [1]
    assert not assess(vote, "A", groups)["passable"]
    assert compare({0: True, 1: True}, {0: False, 1: True})["local_only"] == 1
