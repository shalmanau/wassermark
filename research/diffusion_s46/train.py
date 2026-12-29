"""Public prefix-only forecasts from the frozen OPUS training slice."""

from __future__ import annotations

import argparse
from array import array
import gzip
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from tokenizers import Tokenizer
from wassermark.local_certificate import QWEN_SERIALIZED
from wassermark.wordcode import words

OPUS = "9b0b9580abef16fa28d74d2eeae359844e5ad372ebbfb6f8c8560add85aa69de"
START, STOP = 300000, 400000


def tokenizer(path):
    tok = Tokenizer.from_file(str(path))
    if hashlib.sha256(tok.to_str().encode()).hexdigest() != QWEN_SERIALIZED:
        raise ValueError("use the Qwen3 tokenizer pinned by S36")
    return tok


def examples(path):
    import pyarrow.parquet as pq

    with path.open('rb') as handle:
        if hashlib.file_digest(handle, "sha256").hexdigest() != OPUS:
            raise ValueError("unexpected OPUS input")
    data = pq.ParquetFile(path)
    offset = 0
    for i in range(data.num_row_groups):
        end = offset + data.metadata.row_group(i).num_rows
        if end > START and offset < STOP:
            group = data.read_row_group(i, use_threads=False)
            for row in group['translation'].slice(max(START-offset, 0), min(STOP,end)-max(offset,START)).to_pylist():
                yield row['en']
                yield row['ru']
        offset = end
        if offset >= STOP:
            break


def learn(lines, tok):
    """Use four uint32 columns at most. A zero separates records and languages."""
    ids = {"": 0}
    sequence = array("I")
    for line in lines:
        for t in words(line):
            sequence.append(ids.setdefault(t, len(ids)))
        sequence.append(0)
    tokens = list(ids)
    heads = np.zeros(len(tokens), dtype=np.uint32)
    for i in range(1, len(ids), 1024):
        batch = tok.encode_batch([" "+s for s in tokens[i:i+1024]], add_special_tokens=False)
        heads[i:i+len(batch)] = [s.ids[0] for s in batch]
        if not all(s.tokens[0].startswith("Ġ") for s in batch):
            raise ValueError("unexpected Qwen space encoding")
    flat = np.frombuffer(sequence, dtype=np.uint32)
    result = {}
    for k in (1, 2, 3):
        windows = np.lib.stride_tricks.sliding_window_view(flat, k+1)
        grouped = windows[np.all(windows != 0, axis=1)]
        grouped[:, -1] = heads[grouped[:, -1]]
        if not len(grouped):
            continue
        grouped = grouped[np.lexsort(grouped.T[::-1])]
        changes = grouped[1:] != grouped[:-1]
        cut = np.r_[0, 1+np.flatnonzero(changes.any(axis=1)), len(grouped)]
        n = np.diff(cut)
        groups = grouped[cut[:-1]]
        same = groups[1:, :-1] == groups[:-1, :-1]
        stop = np.r_[0, 1+np.flatnonzero(~same.all(axis=1)), len(groups)]
        for idx in np.flatnonzero(np.diff(cut[stop]) >= 8):
            left, right = stop[idx], stop[idx+1]
            ctx = " ".join(tokens[j] for j in groups[left, :-1])
            top = np.argsort(-n[left:right], kind="stable")[:4] + left
            result[ctx] = [int(cut[right]-cut[left]),
                           [[int(groups[j, -1]), int(n[j])] for j in top]]
        del windows, grouped, changes, groups, same, stop, cut, n
    return result


def pack(table):
    return json.dumps(table, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()


def load(path):
    return json.loads(gzip.decompress(Path(path).read_bytes()))


def forecast(table, terms, i):
    """Predict the first space-prefixed ID of terms[i] without observing it."""
    for k in range(min(i, 3), 0, -1):
        row = table.get(" ".join(terms[i-k:i]))
        if row is not None:
            n, top = row
            hard = top[0][0] if 3*top[0][1] >= 2*n else None
            return tuple((t,c/(n+4)) for t,c in top), hard
    return (), None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("tokenizer", type=Path)
    parser.add_argument("parquet", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    start = time.perf_counter()
    table = learn(examples(args.parquet), tokenizer(args.tokenizer))
    data = pack(table)
    args.output.write_bytes(gzip.compress(data, compresslevel=6, mtime=0))
    print(json.dumps(dict(contexts=len(table), sha256=hashlib.sha256(data).hexdigest(),
                          size=len(data), gzip=args.output.stat().st_size,
                          seconds=time.perf_counter()-start)))


if __name__ == "__main__":
    main()
