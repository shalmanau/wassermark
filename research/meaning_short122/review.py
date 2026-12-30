"""Show all S122 edits in article context without tree statistics or rankings."""
from collections import defaultdict
import argparse
import json
from pathlib import Path
from random import Random

from .data import documents


def selected(records):
    if len(records) <= 300:
        return records
    return Random(12201).sample(records, 300)


def review(docs, records, *, individual=False):
    groups = defaultdict(list)
    for row in selected(records):
        groups[row["doc"]].append(row)
    for doc in docs:
        cases = groups[doc.name]
        body = doc.text
        print(f"\n{doc.name} n={len(cases)}")
        if individual:
            for i,row in enumerate(cases,1):
                e = row["edit"]
                a,b = e["start"],e["end"]
                offset,source = doc.units[row["sentence"]]
                context = body[max(offset,a-75):a] + f'[{body[a:b]} → {e["text"]}]' + body[b:min(offset+len(source),b+75)]
                print(f"{i:2d}",context)
            continue
        updates = defaultdict(list)
        for i,row in enumerate(cases,1):
            e = row["edit"]
            updates[e["start"],e["end"]].append(f'{i} → {e["text"]}')
        for (a,b), alternatives in sorted(updates.items(),reverse=True):
            body = body[:a] + f'[{body[a:b]} | {" | ".join(alternatives)}]' + body[b:]
        print(body)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("pairs", type=Path)
    cli.add_argument("inputs", type=Path, nargs="+")
    cli.add_argument("--individual",action="store_true")
    opt = cli.parse_args()
    review(documents(opt.inputs), json.loads(opt.pairs.read_bytes())["records"],individual=opt.individual)
