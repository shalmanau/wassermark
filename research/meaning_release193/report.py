"""Measure the frozen release with the entire set of 40 articles as denominator."""
from pathlib import Path
from research.meaning_native.panels import lines, emit
from research.meaning_native.outcomes import reviewed
from research.meaning_transfer186.summary import summarize


def run(root):
    rows = lines(root / "metrics.jsonl")
    results = summarize(rows, (0, 10, 20, 30))
    results["arms"] = {"local":"32 random bits", "comparison":"two random lowercase Russian letters"}
    other = [dict(id=r["id"], clean=r["trials"]["ru"]["ok"]) for r in rows]
    reviewed(rows, other, root/"ratings", results)
    for k in ("local","comparison"):
        r = results["review"][k]
        print(k, r["passed"], r["spotless"], r["defects"], r["shared"], r["agree"])
    emit(root / "report.json", results)


if __name__ == "__main__":
    run(Path(__file__).parent)
