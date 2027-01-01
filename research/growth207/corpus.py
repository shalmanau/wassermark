"""Make a compact monolingual corpus for two-sided slot induction. No raw text output."""

from __future__ import annotations

import argparse
from array import array
from collections import Counter
import json
from pathlib import Path
import re
import sys

import pyarrow as pa
import pyarrow.parquet as pq

TOKEN = re.compile(r"[А-Яа-яЁё]+(?:-[А-Яа-яЁё]+)*|[0-9]+(?:-[а-яё]+)?|[A-Za-z]+|[^\s]")
WORD = re.compile(r"[а-яё]+")
LIMIT = 65535
SLOTS = 15000


def batches(source):
    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)
    for batch in pq.ParquetFile(source).iter_batches(
        batch_size=256, columns=["text"], use_threads=False
    ):
        result = []
        for article in batch.column(0).to_pylist():
            for line in article.splitlines():
                if len(line) < 30:
                    continue
                prev = "."
                result.append(".")
                for w in TOKEN.findall(line):
                    if w[0].isdecimal():
                        w = "<year>" if len(w) == 4 and w[0] in "12" else "<num>"
                    elif w[0].isupper() and prev in ".!?":
                        w = w.lower()
                    result.append(w)
                    prev = w
                result.append("")
            result.append("")
        yield result


def encode(source, folder):
    freq = Counter(w for words in batches(source) for w in words)
    order = [w for w, _ in freq.most_common(LIMIT + 2) if w]
    candidates = [w for w in order if WORD.fullmatch(w)][:SLOTS]
    used = set(candidates)
    vocab = ([""] + candidates + [w for w in order if w not in used])[: LIMIT + 1]
    codes = {w: i for i, w in enumerate(vocab)}
    print("counts", sum(freq.values()), len(freq), len(candidates), flush=True)
    (folder / "vocab.json").write_text(json.dumps(vocab, ensure_ascii=False))
    del freq
    assert sys.byteorder == "little"
    with (folder / "corpus.bin").open("xb") as file:
        for words in batches(source):
            array("H", (codes.get(w, 0) for w in words)).tofile(file)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("source", type=Path)
    cli.add_argument("folder", type=Path)
    args = cli.parse_args()
    encode(args.source, args.folder)
