"""Development only. Capacity of order alternatives after direct author inspection."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import re

from wassermark.meaning_boundary import bound
from wassermark.meaning_text import Edit

from .compare import describe
from .diagnostics import annotate
from .novel import novel


def restore(text, item):
    old, new = item["change"].split(" → ")
    matches = []
    for m in re.finditer(re.escape(old), text):
        if not item["offset"] <= m.start() < item["offset"] + 740:
            continue
        e = Edit(m.start(), m.end(), new, 1.5, "growth-order-" + item["kind"])
        if annotate(text, e) == item["sample"]:
            matches.append(e)
    assert len(matches) == 1
    return matches[0]


def recover(work):
    raw = json.loads((work / "orders-review.json").read_text())
    dev = [json.loads(line) for line in (work / "dev.jsonl").read_text().splitlines()]
    stats = json.loads((work / "diagnostics.json").read_text())["articles"]
    reviewed = json.loads((work / "dev-private.json").read_text())
    batches = []
    samples = []
    for index, row in enumerate(dev):
        text = row["text"]
        base = json.loads((work / "base" / f"{row['id']}.json").read_text())
        bank = [Edit(**v) for v in base["bank"]]
        extra = [Edit(**v) for v in reviewed[index]["extra"]]
        options = {}
        for label, item in enumerate(raw):
            if item["doc"] == index:
                e = restore(text, item)
                options.setdefault((e.start, e.end, e.text), (e, label))
        added = list(novel(text, bank, [e for e, _ in options.values()]))
        assert len(added) == stats[index]["orders"]["count"]
        delta = bound(text, bank + added) - base["capacity"]
        assert abs(delta - stats[index]["orders"]["delta"]) < 1e-8
        entries = []
        for e in added:
            _, label = options[e.start, e.end, e.text]
            entries.append((label, e))
            samples.append(f"{label}\t{raw[label]['kind']}\t{raw[label]['sample']}\n")
        batches.append((text, bank, extra, entries))
    assert len(samples) == 219
    path = work / "dev-orders.tsv"
    path.write_text("".join(sorted(samples, key=lambda x: int(x.split()[0]))))
    return batches, sha256(path.read_bytes()).hexdigest()


def inspect(work, decisions):
    batches, digest = recover(work)
    if decisions is None:
        print("219 unique order alternatives, SHA-256", digest)
        return
    review = json.loads(decisions.read_text())
    assert digest == review["sha256"]
    accepted = set(review["accepted"])
    assert len(accepted) == len(review["accepted"])
    seen = set()
    values = defaultdict(list)
    kinds, approved = Counter(), Counter()
    retained = 0
    for text, bank, extra, entries in batches:
        base = bound(text, bank)
        ok = []
        for idx, e in entries:
            seen.add(idx)
            kinds[e.kind] += 1
            if idx in accepted:
                ok.append(e)
                approved[e.kind] += 1
        unique = list(novel(text, bank + extra, ok))
        retained += len(unique)
        for key, items in (
            ("manual", ok), ("frozen", extra), ("joint", extra + unique),
        ):
            values[key].append(bound(text, bank + items) - base)
    assert accepted <= seen
    out = dict(
        reviewed=len(seen), accepted=len(accepted), additional=retained,
        groups={kind: [approved[kind], total] for kind, total in kinds.items()},
        totals={k: dict(**describe(v), at_least_five=sum(x >= 5 - 1e-10 for x in v))
                for k, v in values.items()},
        per_article=dict(values),
    )
    print(out["totals"], "additional", retained)
    (work / "ceiling.json").write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("work", type=Path)
    cli.add_argument("--decisions", type=Path)
    inspect(**vars(cli.parse_args()))
