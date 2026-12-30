"""Common independent offsets. Protected variants share the original A offset."""
from __future__ import annotations

import argparse
from collections import Counter
from fractions import Fraction
import json
from math import sqrt
from pathlib import Path
from random import Random

from .sources import KEYS, sources
from wassermark import meaning_text as old
from wassermark import meaning_short_compat as compat
from wassermark import meaning_short_repair as short


def bounds(n):
    g = old.check_width(n, True)
    base = Fraction(1, 1 << old.CHECK)
    first = Fraction(1+old.MASK*n, 1 << g)
    plan = short.schedule(n, "long4")
    e = 1 + plan.reserve*Fraction(short._EXTRA, short._DEN)
    branch = e * plan.volume / (1 << plan.check)
    extension = Fraction()
    limits = compat.budget(n)
    if limits:
        mass = Fraction(2*59, 256) + Fraction(197, 256 << limits.suffix)
        extension = mass*(n+1)/(1 << limits.check)
    assert first + extension <= base and branch <= base
    return dict(legacy=base+first, only_new=base+branch, wide=base+first+branch,
                centers=base+Fraction(1, 1 << g)+branch, tight=base+first+extension)


def compare(doc, repetitions, rng):
    p = old._pieces(doc.text)
    limits = compat.budget(p.n)
    a = old._Profile(p, True, old.SEED)
    b = old._Profile(p, False, old.SEED)
    c = short._Profile(p, old.SEED, "long4")
    d = compat._Extra(p, old.SEED, limits) if limits else None
    profiles = [a, b, c] + ([d] if d else [])
    offsets = [(profile, profile.value() ^ profile.offset) for profile in profiles]
    counts = Counter()
    public = Counter()
    for key in KEYS:
        first = old.decode(doc.text, key=key)
        one = short.decode(doc.text, key=key, scheme="long4")
        merged = compat.decode(doc.text, key=key)
        public.update(legacy=int(first is not None), only_new=int(one is not None),
                      tight=int(bool(merged.records)), ambiguous=int(merged.status=="ambiguous"))
    for profile, raw in offsets:
        profile.value = lambda p=profile, x=raw: p.offset ^ x
    for _ in range(repetitions):
        a.offset = c.offset = rng.getrandbits(old.WIDTH)
        if d:
            d.offset = a.offset
        b.offset = rng.getrandbits(old.WIDTH)
        legacy, compact, one = a.read(), b.read(), c.read()
        extension = d.read() if d else None
        merged = compat._resolve(legacy, extension, compact)
        if legacy or compact:
            counts["legacy"] += 1
        if one or compact:
            counts["only_new"] += 1
        if legacy or one or compact:
            counts["wide"] += 1
        if (legacy and not legacy.corrected) or one or compact:
            counts["centers"] += 1
        if merged.records:
            counts["tight"] += 1
        if merged.status == "ambiguous":
            counts["ambiguous"] += 1
        if legacy and one and legacy.message != one.message:
            counts["clash_wide"] += 1
        if legacy and extension and legacy.message != extension.message:
            counts["clash_tight"] += 1
    return dict(id=doc.label, n=p.n, shifts=repetitions,
                bounds={k: float(v) for k, v in bounds(p.n).items()},
                public=public, counts=counts)


def wilson(x, n):
    z = 1.959963984540054
    middle = x+z*z/2
    radius = z*sqrt(x*(1-x/n)+z*z/4)
    return [round((middle+i*radius)/(n+z*z), 9) for i in (-1, 1)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--repetitions", type=int, default=15_000)
    args = parser.parse_args()
    rng = Random(10471)
    peak, where = {}, {}
    enabled = 0
    for n in range(1, 30001):
        enabled += int(compat.budget(n) is not None)
        for k, v in bounds(n).items():
            if k not in peak or v > peak[k]:
                peak[k], where[k] = v, n
    summary = dict(through=30000, enabled=enabled,
                   maximum={k: dict(bound=float(v), n=where[k]) for k, v in peak.items()})
    rows = []
    counts, public = Counter(), Counter()
    for doc in sources(args.root, ("fast", "s89")):
        row = compare(doc, args.repetitions, rng)
        rows.append(row)
        counts.update(row["counts"])
        public.update(row["public"])
        print(row["id"], row["counts"], flush=True)
    total = sum(r["shifts"] for r in rows)
    stats = {k:dict(n=counts[k], interval=wilson(counts[k], total),
                    upper=sum(r["bounds"][k] for r in rows)/len(rows)) for k in peak}
    summary.update(total=total, counts=counts, estimates=stats, public=public, rows=rows)
    args.output.write_text(json.dumps(summary, indent=2)+"\n")
    print(summary["maximum"], counts, public)


if __name__ == "__main__":
    main()
