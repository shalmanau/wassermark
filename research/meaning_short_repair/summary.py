"""Summarize paired successes and costs without pooling related corpora."""
import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean

HOME = Path(__file__).parent


def report():
    cases = defaultdict(dict)
    for path in sorted((HOME/"tables").glob("*.csv")):
        with path.open() as stream:
            for r in csv.DictReader(stream):
                family = r["family"]
                if family == "bank3":
                    family += "_long" if int(r["n"]) >= 64 else "_dev"
                cases[family, r["scheme"]][r["doc"],r["key"]] = r
    rows = []
    for (family, scheme), sample in cases.items():
        ref = cases[family,"q6"]
        assert sample.keys() == ref.keys()
        for message in ("h", "hu"):
            def writes(records):
                return {k for k, row in records.items() if int(row[message+"_success"])}
            old, new = writes(ref), writes(sample)
            shared = old & new
            def price(records):
                return round(mean(float(records[k][message+"_price"]) for k in shared), 4) if shared else ""
            rows.append(dict(family=family, scheme=scheme, message=message, total=len(sample),
                             success=len(new), added=len(new-old), lost=len(old-new), common=len(shared),
                             old_price=price(ref), new_price=price(sample),
                             effective=round(mean(float(r["bits"]) for r in sample.values()), 4)))
    with (HOME/"summary.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    report()
