"""Probe the joint address on the same strings and on all class pairings."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from itertools import product
import json
from pathlib import Path
from random import Random
from statistics import median

from wassermark.meaning_text import valid_message

from .codec import CAPITAL, NUMBER, SEPARATORS
from .joint import BASE_BITS, Joint, independent_model
from .samples import HERE, changes, documents


def observation(joint, changed, a, x, b, y, sep, rng):
    text = x + SEPARATORS[sep] + y
    if not valid_message(text):
        return dict(state="length")
    packets = list(joint.pair_codes(a, x, b, y, sep))
    if not packets:
        return dict(state="collision")
    data = dict(state="ok", width=packets[0].width, codes=len(packets))
    for k, packet in enumerate(packets):
        raw = packet.value | (rng.getrandbits(256) << packet.width)
        assert joint.unpack(raw) == text
        for label, other in changed.items():
            present = other.book.retains(packet)
            got = other.unpack(raw)
            status = "ok" if got == text else "lost" if not got else "wrong"
            assert not (status == "wrong" and present)
            if k == 0:
                data[label] = ("present_" if present else "absent_") + status
    return data


def aggregate(rows):
    widths = [r["width"] for r in rows if "width" in r]
    return dict(
        total=len(rows),
        state=dict(Counter(r["state"] for r in rows)),
        median=median(widths) if widths else None,
        widths=dict(Counter(widths)),
        available_tables=dict(Counter(r["codes"] for r in rows if "codes" in r)),
        one=dict(Counter(r["one"] for r in rows if "one" in r)),
        dozen=dict(Counter(r["dozen"] for r in rows if "dozen" in r)),
    )


def run(base):
    main, control, predictions, first = [], defaultdict(list), [], {}
    for row, bank, book, samples in documents(base):
        joint = Joint(book)
        rng = Random(f"S202-B:{row['id']}")
        changed = {k: Joint(b) for k, (b, _) in changes(row, bank).items()}
        m, n = len(book.items[CAPITAL]), len(book.items[NUMBER])
        if m and n:
            width = BASE_BITS[CAPITAL] + BASE_BITS[NUMBER]
            p = independent_model(m, n, 1 << width)
            p4 = independent_model(m, n, 1 << (width + 4))
        for i, message in enumerate(samples["pair"]):
            x, y = message.split(" / ")
            current = observation(joint, changed, CAPITAL, x, NUMBER, y, 2, rng)
            main.append(current)
            predictions.append((p, 1 - (1 - p) ** 3 * (1 - p4)))
            if i == 0:
                first[row["id"]] = current
        for a, b in product(range(4), repeat=2):
            bucket = control[f"{a}{b}"]
            if not book.items[a] or not book.items[b]:
                bucket.append(dict(state="empty"))
                continue
            x, y = [rng.choice(sorted(book.items[k])) for k in (a, b)]
            bucket.append(observation(joint, changed, a, x, b, y, rng.randrange(4), rng))
        if len(first) % 10 == 0:
            print(len(first))
    d = dict(
        main=aggregate(main), first=first,
        model_expected=[round(sum(col), 3) for col in zip(*predictions)],
        control_all=aggregate([r for rows in control.values() for r in rows]),
        control={k: aggregate(rows) for k, rows in control.items()},
    )
    print(d["main"], d["model_expected"])
    print(d["control_all"])
    (HERE / "pair_source.json").write_text(json.dumps(d, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("base", type=Path)
    run(parser.parse_args().base)
