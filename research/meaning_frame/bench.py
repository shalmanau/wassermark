"""Frame arithmetic, differential lengths and CPU time, without a cover corpus."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from itertools import product
import math
from pathlib import Path
import platform
from random import Random
from statistics import median
import string
from time import perf_counter_ns

from wassermark import meaning_frame as new
from wassermark import meaning_code as old

SEEDS = (92011, 92029, 92043)
EN = string.ascii_lowercase
RU = "абвгдеёжзийклмнопрстуфхцчшщъыьэюя"
DIGITS = string.digits
BOTH = EN + EN.upper() + RU + RU.upper() + DIGITS
OUT = Path(__file__).parent


def scalar(rng, size):
    if size == 1:
        return chr(rng.randrange(128))
    if size == 2:
        return chr(rng.randrange(128, 2048))
    if size == 3:
        point = rng.randrange(2048, 65536 - 2048)
        return chr(point if point < 0xD800 else point + 2048)
    return chr(rng.randrange(65536, 0x110000))


def unicode_string(rng, remaining):
    text = []
    while remaining:
        size = rng.randint(1, min(4, remaining))
        text.append(scalar(rng, size))
        remaining -= size
    return "".join(text)


def trial(text):
    before = old.serialize(text)
    assert old.deserialize(*before) == text.encode()
    value, width = new.serialize(text)
    assert new.deserialize(value, width) == text
    assert new.deserialize(value | (0x4BC3 << width), width + 16) == text
    assert new.deserialize(value & ((1 << (width - 1)) - 1), width - 1) is None
    return before[1], width


def summarize(records):
    total = sum(records.values())
    cols = ("old", "new", "saved")
    result = dict(total=total)
    for i, label in enumerate(cols):
        counts = Counter()
        for (old_width, width), n in records.items():
            counts[(old_width, width, old_width - width)[i]] += n
        result[label] = dict(min=min(counts), max=max(counts),
                             mean=sum(k * n for k, n in counts.items()) / total)
    for label, relation in (("shorter", 1), ("same", 0), ("longer", -1)):
        result[label] = sum(n for (a, b), n in records.items()
                            if (a > b) - (a < b) == relation)
    return result


def short_classes():
    table = {}
    seen = set()
    for n in (0, 1, 2):
        for chars in product(BOTH, repeat=n):
            text = "".join(chars)
            before, width = trial(text)
            code, _ = new.serialize(text)
            for ext in range(code, 1 << 16, 1 << width):
                assert ext not in seen
                seen.add(ext)
            table.setdefault(width, Counter())[before, width] += 1
    assert len(seen) == 61_434
    costs = Counter()
    end = 0
    for start, spec in new._RECORDS:
        step = 1 << (new._DEPTH - spec.width)
        assert not start % step and start >= end
        end = start + step * spec.count
        costs["general" if start < 1 << (new._DEPTH - 4) else "short"] += step * spec.count
    assert end <= 1 << new._DEPTH
    return dict(blocks=len(new._RECORDS), max_width=new.MAX_WIDTH, short_used=len(seen),
                units={k: v / (1 << (new._DEPTH - 16)) for k, v in costs.items()},
                widths={k: summarize(table[k]) for k in sorted(table)})


def all_scalars():
    counts = Counter()
    for cp in range(0x110000):
        if 0xD800 <= cp < 0xE000:
            continue
        text = chr(cp)
        value, width = new.serialize(text)
        assert new.deserialize(value, width) == text
        counts[old.serialize(text)[1], width] += 1
    return dict(summary=summarize(counts),
                detail=[dict(old=k[0], new=k[1], count=v) for k, v in sorted(counts.items())])


def messages():
    for seed in SEEDS:
        rng = Random(seed)
        for tag, alphabet in (("latin", EN), ("russian", RU)):
            for n in range(3, 9):
                for _ in range(20):
                    word = "".join(rng.choices(alphabet, k=n))
                    yield tag + "_lower", word
                    yield tag + "_upper", word.upper()
                    yield tag + "_initial", word.capitalize()
            for n in range(3, 17):
                for _ in range(20):
                    word = "".join(rng.choices(alphabet, k=n))
                    # Initial uppercase, one embedded space and optional punctuation.
                    p = rng.randrange(1, n - 1)
                    text = word[:p].capitalize() + " " + word[p + 1:]
                    yield tag + "_space", text
                    yield tag + "_punct", text[:-1] + rng.choice(",.!?:;-")
        for n in range(3, 17):
            for _ in range(20):
                suffix = "".join(rng.choices(DIGITS, k=n - 1))
                yield "number", rng.choice(DIGITS[1:]) + suffix
                yield "leading_zero", "0" + suffix
        for _ in range(80):
            lower = rng.choice("abcdef") + "".join(rng.choices(DIGITS + "abcdef", k=15))
            yield "hex_lower", lower
            yield "hex_upper", lower.upper()
            yield "hex_mixed", lower[0] + rng.choice("ABCDEF") + lower[2:]
        for n in range(1, 97):
            for _ in range(40):
                text = unicode_string(rng, n)
                assert len(text.encode()) == n
                yield "unicode", text


def lengths():
    summary, per_size = {}, {}
    for kind, text in messages():
        sizes = trial(text)
        n = len(text.encode()) if kind == "unicode" else len(text)
        summary.setdefault(kind, Counter())[sizes] += 1
        per_size.setdefault(kind, {}).setdefault(n, Counter())[sizes] += 1
    return dict(summary={k: summarize(v) for k, v in summary.items()},
                per_size={k: {n: summarize(d) for n, d in rows.items()}
                          for k, rows in per_size.items()})


def random_bits():
    counts = Counter()
    for seed in SEEDS:
        rng = Random(seed + 5000)
        for _ in range(10000):
            width = rng.randrange(1025)
            value = rng.getrandbits(width)
            text = new.deserialize(value, width)
            if text is not None:
                v, w = new.serialize(text)
                assert w <= width and v == value & ((1 << w) - 1)
                counts["canonical"] += 1
            else:
                counts["rejected"] += 1
    return counts


def timing():
    def measure(f, rows):
        for row in rows[:10]:
            f(row)
        values = []
        for row in rows:
            start = perf_counter_ns()
            f(row)
            values.append(perf_counter_ns() - start)
        return dict(n=len(values), median_us=median(values) / 1000,
                    p95_us=sorted(values)[math.ceil(.95 * len(values)) - 1] / 1000)

    rng = Random(92317)
    cases = dict(short=["".join(rng.choices(BOTH, k=rng.randint(1, 2))) for _ in range(2000)],
                 russian=["".join(rng.choices(RU + " ", k=16)) for _ in range(2000)],
                 full=[unicode_string(rng, 96) for _ in range(2000)])
    out = dict(python=platform.python_version(), machine=platform.machine(),
               catalogue=measure(lambda _: new._catalogue(), [None] * 30))
    for label, rows in cases.items():
        out[label] = {}
        for tag, method in (("m87", old), ("s92", new)):
            codes = [method.serialize(r) for r in rows]
            out[label][tag] = dict(write=measure(method.serialize, rows),
                                   read=measure(lambda x: method.deserialize(*x), codes))
    return out


if __name__ == "__main__":
    jobs = dict(short=short_classes, lengths=lengths, bits=random_bits,
                timing=timing, scalars=all_scalars)
    parser = argparse.ArgumentParser()
    parser.add_argument("job", choices=list(jobs) + ["all"])
    which = parser.parse_args().job
    for label, f in jobs.items():
        if which in ("all", label):
            print(label, flush=True)
            data = json.dumps(f(), ensure_ascii=False, indent=2)
            (OUT / f"{label}.json").write_text(data + "\n", encoding="utf-8")
