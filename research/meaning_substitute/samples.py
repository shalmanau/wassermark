"""Sample labelled windows from permitted *training* articles, never studio traffic."""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
import random
import time

import pyarrow.parquet as pq

from wassermark.meaning_substitute import _load, _options, _scores, _context


def material(pqfile: Path):
    # All rows 14000..34999 are disjoint from development and final evaluation.
    at = 0
    for b in pq.ParquetFile(pqfile).iter_batches(
        columns=["id", "text"], batch_size=1000
    ):
        left = max(0, 14000 - at)
        r = min(b.num_rows, 35000 - at)
        if r > left:
            yield from b.slice(left, r - left).to_pylist()
        at += b.num_rows
        if at >= 35000:
            break


def sample(wiki, bank, m):
    rng = random.Random(15403)
    docs = list(material(wiki))
    rng.shuffle(docs)
    selected = []
    seen = set()
    counts = Counter()
    for doc in docs:
        ops = list(_options(doc["text"][:6000], bank, m.graph))
        rng.shuffle(ops)
        used = 0
        for o in ops:
            key = o.edge.old, o.edge.new
            ctx = o.old, o.left, o.right
            if (
                ctx in seen
                or counts[key] >= 17
                or used >= 18
                or len(" ".join(o.left + o.right)) < 15
            ):
                continue
            seen.add(ctx)
            counts[key] += 1
            used += 1
            selected.append((doc["id"], o, _context(bank, o)))
            if len(selected) == 1600:
                rng.shuffle(selected)
                return selected
    raise RuntimeError("training pool smaller than planned")


def main():
    cli = argparse.ArgumentParser()
    for name in ("model", "asset", "wiki", "output"):
        cli.add_argument(name, type=Path)
    cli.add_argument(
        "--no-t5",
        action="store_true",
        help="Skip the optional neural ablation when building the production model.",
    )
    opt = cli.parse_args()
    t = time.monotonic()
    bank = _load(opt.asset)
    if opt.no_t5:
        from wassermark.meaning_substitute import _models

        model = _models(opt.model)
    else:
        from wassermark.meaning_models import Models

        model = Models(opt.model, threads=1)
    data = sample(opt.wiki, bank, model)
    print(len(data), round(time.monotonic() - t, 2), flush=True)
    identity = json.dumps(
        [(d, o.start, o.old, o.new) for d, o, c in data], ensure_ascii=False
    )
    sample_hash = sha256(identity.encode()).hexdigest()
    if (
        sample_hash
        != "840ebf9bad19c659fb524b1ec56c68ecac2b27bea573536df9660311478aea9b"
    ):
        raise ValueError(
            f"Training windows do not match annotations, digest {sample_hash}"
        )
    print("sample", sample_hash, flush=True)
    with (opt.output / "windows.txt").open("w", encoding="utf-8") as f:
        for i, (doc, o, c) in enumerate(data):
            print(
                i,
                " ".join(o.left[-4:]),
                f"{o.old}→{o.new}",
                " ".join(o.right[:4]),
                file=f,
            )
    with (opt.output / "train.jsonl").open("w", encoding="utf-8") as f:
        for ix in range(0, len(data), 100):
            block = data[ix : ix + 100]
            scores = (
                [[] for _ in block]
                if opt.no_t5
                else _scores(model, [o for d, o, c in block], 5)
            )
            for (doc, o, c), s in zip(block, scores, strict=True):
                item = dict(id=doc, op=asdict(o), context=c, scores=s)
                print(json.dumps(item, ensure_ascii=False), file=f)
            f.flush()
            print(ix, round(time.monotonic() - t, 2), flush=True)


if __name__ == "__main__":
    main()
