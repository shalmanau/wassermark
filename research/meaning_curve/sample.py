"""One fixed prefix per length and article, no encoder, no capacity estimates."""

from __future__ import annotations

import argparse
import json
import random
import re
from hashlib import sha256
from pathlib import Path

from research.meaning_native.dataset import excerpt
from wassermark.meaning_editor import sentences
from wassermark.meaning_text import WORD_RE

TARGETS = (500, 750, 1000, 1250, 1500, 2000)


def choose(text):
    text = re.sub(r"[ \u00a0\u202f\t]+", " ", text.strip())
    if not 9900 <= len(text) <= 120000:
        return None
    cover = excerpt(text, True)
    if not cover:
        return None
    start = text.index(cover)
    source = text[start : start + 25000]
    spans = {}
    ends = [m.end() for m in WORD_RE.finditer(source)]
    if len(ends) < 1968:
        return None
    from bisect import bisect_right

    for at, s in sentences(source):
        if not s.endswith((".", "?", "!")):
            continue
        i = at + len(s)
        length = bisect_right(ends, i)
        if length > 2032:
            break
        fragment = source[:i]
        if fragment.count("«") != fragment.count("»") or fragment.count("(") != fragment.count(")"):
            continue
        for target in TARGETS:
            if target == 1000:
                continue
            delta = abs(length - target)
            if delta <= 32 and (target not in spans or delta < spans[target][0]):
                spans[target] = (delta, length, i)
    spans[1000] = (0, 1000, len(cover))
    if set(spans) != set(TARGETS):
        return None
    return dict(text=source[: spans[2000][2]], cuts={n: spans[n][1:] for n in TARGETS})


def generate(source, dest, n=24, seed=180):
    import pyarrow.parquet as pq

    all_docs = []
    for block in pq.ParquetFile(source).iter_batches(
        batch_size=1024, columns=["id", "text", "url", "title"]
    ):
        for d in block.to_pylist():
            got = choose(d["text"])
            if got:
                all_docs.append({**d, **got})
    if len(all_docs) < n:
        raise RuntimeError(f"Only {len(all_docs)} eligible articles.")
    random.Random(seed).shuffle(all_docs)
    with dest.open("w") as out:
        for record in all_docs[:n]:
            print(json.dumps(record, ensure_ascii=False), file=out)
    print("eligible", len(all_docs), "selected", n, sha256(dest.read_bytes()).hexdigest())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("dest", type=Path)
    generate(**vars(p.parse_args()))
