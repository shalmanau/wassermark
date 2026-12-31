"""Recompute the S186 technical metrics without any news text."""
from pathlib import Path
from statistics import median

from research.meaning_letters.report import fractionate
from research.meaning_native.panels import lines, emit


def summarize(rows, starts=(0, 20)):
    assert len({r["id"] for r in rows}) == len(rows) == 40
    assert [r["index"] for r in rows] == list(range(40))
    assert {r["words"] for r in rows} == {1000}
    time = [r["proposals"] + r["prepare"] + r["trials"]["raw0"]["seconds"] for r in rows]
    return dict(
        trials={k: fractionate(rows, k) for k in rows[0]["trials"]},
        cold_seconds=[time[i] for i in starts],
        warm_seconds=median(t for i, t in enumerate(time) if i not in starts),
        median_capacity=median(r["capacity"] for r in rows),
    )


if __name__ == "__main__":
    root = Path(__file__).parent
    emit(root / "report.json", summarize(lines(root / "metrics.jsonl")))
