"""The T extension selects on availability only and reuses the first report."""

from .extension import preferred, summarize
from .third_dev import summary


def test_prefer_stronger_without_looking_at_attacks_or_price():
    no = dict(clean="refused")
    lower = dict(clean="ok", depth=1, cost=2, split2="ok")
    strong = dict(clean="ok", depth=3, cost=120, split2="miss")
    assert preferred(dict(lower=lower, third=strong)) is strong
    assert preferred(dict(lower=lower, third=no)) is lower
    assert preferred(dict(lower=no, third=strong)) is strong
    assert preferred(dict(lower=no, third=no)) is no


def test_same_metrics_and_per_level_counts():
    no = dict(clean="refused")

    def packet(depth):
        return dict(clean="ok", depth=depth, cost=10 * depth, edits=2, ready=depth == 3)

    records = [
        dict(index=i, raw_accept=False,
             lower=packet(i % 2 + 1) if i < 60 else no,
             third=packet(3) if i % 4 == 0 else no)
        for i in range(80)
    ]
    first = summary(records)
    second = summarize(records, 0)
    for name in ("lower", "third"):
        for key in ("cost", "edits", "ready"):
            assert first[name][key] == second[name][key]
        assert first[name]["outcomes"]["clean"] == second[name]["outcomes"]["clean"]
    assert second["combined"]["sent"] == 65
    assert second["combined"]["by_depth"]["3"]["n"] == 20
    assert second["both"] == 15
