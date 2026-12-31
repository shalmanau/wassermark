"""Use documents, not arbitrary repeats, as the independent observations."""
from collections import Counter
from pathlib import Path
from statistics import median

from research.meaning_native.panels import lines, emit
from research.meaning_native.outcomes import fraction


def metrics(rows):
    assert [r["index"] for r in rows] == list(range(40))
    assert len({r["id"] for r in rows}) == 40
    assert all([t["attempt"] for t in r["trials"]] == list(range(10)) for r in rows)
    trials = [t for r in rows for t in r["trials"]]
    modes = {}

    def n(r):
        return sum(t.get("exact", False) for t in r["trials"])

    def report(group):
        counts = Counter(n(r) for r in group)
        return dict(n=len(group), exact=sum(map(n, group)), all=fraction(counts[10], len(group)),
                    none=counts[0], partial=len(group)-counts[0]-counts[10], counts=dict(sorted(counts.items())))

    for name, a, b in (("low", 0, 40), ("middle", 40, 50), ("high", 50, float("inf"))):
        modes[name] = report([r for r in rows if a <= r["capacity"] < b])
    return dict(documents=report(rows), groups=modes, sent=sum(t["sent"] for t in trials),
                normalized=sum(t.get("normalized", False) for t in trials),
                wrong=sum(t.get("wrong", False) for t in trials),
                false_read=sum(t.get("false_read", False) for t in trials),
                median_changes=median(t["changes"] for t in trials if t["sent"]),
                by_seed=[sum(r["trials"][k].get("exact", False) for r in rows) for k in range(10)])


if __name__ == "__main__":
    root = Path(__file__).parent
    out = {k: metrics(lines(root/(k+".jsonl"))) for k in ("wiki", "news")}
    for k, v in out.items():
        print(k, v["documents"], v["sent"], v["normalized"], v["wrong"], v["false_read"], v["by_seed"])
        print([(w, a["n"], a["exact"], a["all"]["k"]) for w, a in v["groups"].items()])
    emit(root / "report.json", out)
