"""Unmarked articles from an independent region of the public RU dump."""

import argparse
import json
import math
import time
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq

from wassermark.meaning_protocol import Conflict
from wassermark.meaning_protocol import recover as read
from wassermark.meaning_text import WORD_RE


def interval(k, n):
    z = 1.959963985
    p = k / n
    scale = 1 + z * z / n
    mid = (p + z * z / 2 / n) / scale
    h = z * math.sqrt(p * (1 - p) / n + z * z / 4 / n**2) / scale
    return [max(0, mid - h), min(1, mid + h)]


def run(path, skip, count, exact=False):
    trial, modes, failures = 0, Counter(), []
    total_len = 0
    start = time.monotonic()
    cursor = 0

    def number():
        sure = sum(
            n
            for tag, n in modes.items()
            if tag not in ("ambiguous", "empty") and not tag.startswith("tentative ")
        )
        return dict(
            skip=skip,
            cursor=cursor,
            n=trial,
            mean_length=total_len / trial,
            modes=modes,
            confirmed=sure,
            confirmed_rate=sure / trial,
            wilson95=interval(sure, trial),
            ids=failures,
            seconds=time.monotonic() - start,
        )

    for block in pq.ParquetFile(path).iter_batches(2048, columns=["id", "text"]):
        for obj in block.to_pylist():
            cursor += 1
            if cursor <= skip:
                continue
            t = obj["text"]
            if len(t) < 300:
                continue
            words = list(WORD_RE.finditer(t[:18000]))
            if len(words) < (1000 if exact else 100):
                continue
            t = t[: words[min(len(words), 1000) - 1].end()]
            total_len += min(len(words), 1000)
            trial += 1
            found = read(t)
            if isinstance(found, Conflict):
                tag = "ambiguous"
            elif found:
                tag = ("tentative " if found.tentative else "") + found.method
            else:
                tag = "empty"
            modes[tag] += 1
            if tag != "empty":
                failures.append((obj["id"], tag))
            if trial % 5000 == 0:
                print(trial, dict(modes), round(time.monotonic() - start, 1), flush=True)
            if trial == count:
                return number()
    if exact and trial:
        return number()
    raise RuntimeError("not enough documents")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--skip", type=int, default=20000)
    p.add_argument("--count", type=int, default=20000)
    p.add_argument("--exact", action="store_true")
    a = p.parse_args()
    out = run(a.source, a.skip, a.count, a.exact)
    a.out.write_text(json.dumps(out, indent=2) + "\n")
    print({k: v for k, v in out.items() if k != "ids"})
