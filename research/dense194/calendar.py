"""Upper limit for an optional noun in a complete Russian calendar date."""

from __future__ import annotations

from pathlib import Path
import re
import sys
import json
from datetime import date
from statistics import median, mean
from collections import Counter

from wassermark.meaning_native import _span_key, safe_bank, prepare
from wassermark.meaning_text import Edit
from wassermark.meaning_values import equivalent
from wassermark.meaning_boundary import bound
from .baselines import dataset

_MONTHS = "января февраля марта апреля мая июня июля августа сентября октября ноября декабря".split()
_DATE = re.compile(
    r"\b([1-9]|[12]\d|3[01]) (" + "|".join(_MONTHS) + r") ([12]\d{3})( года)?(?![А-Яа-яёЁ0-9-])"
)


def generate(text):
    matches = list(_DATE.finditer(text))
    bare = any(not m[4] for m in matches)
    for m in matches:
        try:
            date(int(m[3]), _MONTHS.index(m[2]) + 1, int(m[1]))
        except ValueError:
            continue
        if not m[4]:
            continue
        if not equivalent(m[3], text[m.start(3) : m.end()], "values-calendar"):
            continue
        yield Edit(m.start(3), m.end(), m[3], 1.9, "calendar-attested" if bare else "calendar-unobserved")


def run(inp, base, out):
    log = Counter()
    stats = []
    with out.open("w") as stream:
        for d, text in dataset(inp):
            before = [Edit(**x) for x in json.loads((base / (d + ".json")).read_text())["bank"]]
            known = {_span_key(text, x) for x in before}
            add = [
                x
                for x in safe_bank(text, prepare(text, generate(text), compose=False))
                if _span_key(text, x) not in known
            ]
            delta = bound(text, before + add) - bound(text, before)
            for x in add:
                log[x.kind] += 1
                row = dict(
                    doc=d,
                    a=x.kind,
                    old=text[x.start : x.end],
                    new=x.text,
                    window=text[max(0, x.start - 45) : x.start]
                    + "["
                    + text[x.start : x.end]
                    + " → "
                    + x.text
                    + "]"
                    + text[x.end : x.end + 35],
                )
                print(json.dumps(row, ensure_ascii=False), file=stream)
            stats.append(delta)
    print(inp.stem, round(median(stats), 2), round(mean(stats), 2), log)


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
