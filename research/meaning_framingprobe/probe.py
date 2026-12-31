"""S172. Paired alternative reader checks, restricted to old development inputs."""

import json
from collections import Counter
from pathlib import Path

from wassermark.meaning_junction import Junction, TAG
from wassermark.meaning_literal import _HEX
from wassermark.meaning_protocol import read, recover, Conflict
from wassermark.meaning_sparse import Found
from wassermark.meaning_text import SEED, _pieces, _Profile

HERE = Path(__file__).parent
VARIANTS = ("base", "F", "J", "FJ")
MASK = (1 << 11) - 1
TAGS = {"F": _HEX[0], "J": TAG}
OFFSETS = {"F": _HEX[1], "J": 12}


def project(v, method):
    """Retain the low eleven tag bits and exactly the original 32 data bits."""
    return (v & MASK) | (((v >> OFFSETS[method]) & 0xFFFFFFFF) << 11)


def profile(parts, method):
    return Junction(parts, SEED) if method == "J" else _Profile(parts, False, SEED)


def reads(text):
    """Return all four answers. A rejected A/B match still blocks secondary reads."""
    first = read(text)
    if isinstance(first, Conflict) or (first and not first.tentative):
        if isinstance(first, Found) and first.method in ("A", "B"):
            first = recover(text)
        return dict.fromkeys(VARIANTS, first)
    parts = _pieces(text)
    answers = dict.fromkeys(VARIANTS, first)
    if len(parts.tokens) >= 900:
        for method in ("F", "J"):
            value = project(profile(parts, method).value(), method)
            if (value ^ TAGS[method]) & MASK == 0:
                answers[method] = Found(format(value >> 11, "08x"), method)
                if answers["FJ"] is first:
                    answers["FJ"] = answers[method]
    return answers


def strong(value):
    return isinstance(value, Found) and not value.tentative


def negatives():
    import pyarrow.parquet as pq
    from research.meaning_native.negative import interval
    from wassermark.meaning_text import WORD_RE

    source = "/dev/shm/wassermark-native/ru18.parquet"
    data = pq.ParquetFile(source)
    counts = {name: Counter() for name in VARIANTS}
    n = 0
    for block in data.iter_batches(512, columns=["text"], use_threads=False):
        for row in block.to_pylist():
            t = row["text"]
            if len(t) < 300:
                continue
            hits = list(WORD_RE.finditer(t[:18000]))
            if len(hits) < 1000:
                continue
            result = reads(t[:hits[999].end()])
            for name, value in result.items():
                if strong(value):
                    counts[name][value.method] += 1
            n += 1
            if n % 1000 == 0:
                print(n, counts, flush=True)
    assert n == 5443
    summary = {}
    for name in VARIANTS:
        k = counts[name].total()
        extra = k - counts["base"].total()
        summary[name] = dict(n=n, k=k, modes=counts[name], rate=k/n,
                             wilson95=interval(k, n), extra=extra,
                             extra_rate=extra/n, extra_wilson95=interval(extra, n))
    print(summary)
    (HERE / "negatives.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    negatives()
