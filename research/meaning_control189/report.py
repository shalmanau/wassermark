"""Recompute the equal-message reference and transfer checks."""
import json
from pathlib import Path
from statistics import median

from research.meaning_native.panels import lines, emit
from research.meaning_native.outcomes import compare, fraction
from research.meaning_transfer186.summary import summarize


def run(root):
    news = lines(root / "news.jsonl")
    previous = lines(root.parent / "meaning_transfer186/metrics.jsonl")
    wiki = lines(root.parent / "meaning_agreement/final/6eda1e1/metrics.jsonl")
    baseline = json.loads((root / "reference.json").read_bytes())
    assert len({r["id"] for r in baseline}) == len(baseline) == 40
    assert [r["id"] for r in baseline] == [r["id"] for r in wiki]

    def ok(rows, key):
        return {r["id"]: r["trials"][key]["ok"] for r in rows}

    control = {r["id"]: r["clean"] for r in baseline}
    report = dict(
        reference=dict(
            delivered=fraction(sum(control.values()), len(control)),
            unformatted=sum(r["unformatted"] for r in baseline),
            changed_digit_sequences=sum(not r["numbers_same"] for r in baseline),
            median_words_removed=median(r["removed"] for r in baseline),
            writing_sec=median(r["writing"] for r in baseline[1:]),
            reading_sec=median(r["reading"] for r in baseline[1:]),
            paired=compare(ok(wiki, "raw0"), control),
        ),
        wikipedia=summarize(wiki, (0, 14, 27)),
        news=summarize(news),
        news_paired={k: compare(ok(news, k), ok(previous, k)) for k in news[0]["trials"]},
    )
    print(report["reference"], report["news_paired"])
    emit(root / "report.json", report)


if __name__ == "__main__":
    run(Path(__file__).parent)
