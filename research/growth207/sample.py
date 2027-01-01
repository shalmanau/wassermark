"""Corpus splits for S207. Control sampling runs only after a writer freeze."""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import random

from research.meaning_native.dataset import excerpt
from wassermark.meaning_text import WORD_RE


def other_articles(source, used):
    import pyarrow as pa
    import pyarrow.parquet as pq

    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)
    out = []
    offset = 0
    for batch in pq.ParquetFile(source).iter_batches(
        batch_size=1024, columns=["id", "text"], use_threads=False
    ):
        for index, row in enumerate(batch.to_pylist(), offset):
            frag = excerpt(row["text"], exact=True)
            if frag:
                out.append(dict(id=row["id"], text=frag, row=index))
        offset += batch.num_rows
    known = list(out)
    random.Random(318).shuffle(known)
    historic = {str(r["id"]) for r in known[:40]}
    print(len(out), "eligible articles,", len(used & historic), "IDs in both exclusion sets")
    used = used | historic
    out = [r for r in out if str(r["id"]) not in used]
    print(len(out), "eligible unseen articles")
    random.Random(20715).shuffle(out)
    assert len(out) >= 32
    return out[:32]


def sample(known, output, source=None):
    records = [json.loads(line) for line in known.read_text().splitlines()]
    used = {str(row["id"]) for row in records}
    assert len(records) == len(used) == 40
    selected = other_articles(source, used) if source else records[:16]
    assert len({row["id"] for row in selected}) == len(selected)
    with output.open("x") as stream:
        for record in selected:
            assert len(WORD_RE.findall(record["text"])) == 1000
            obj = {k: record[k] for k in ("id", "row", "text")}
            print(json.dumps(obj, ensure_ascii=False), file=stream)
    print(len(selected), sha256(output.read_bytes()).hexdigest())


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("known", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--source", type=Path)
    sample(**vars(cli.parse_args()))
