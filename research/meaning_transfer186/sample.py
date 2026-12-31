"""Fixed cover selection without running the editor."""
from __future__ import annotations

import hashlib
import json
import random
import sys
from pathlib import Path

import pyarrow.parquet as pq

from research.meaning_native.dataset import excerpt

DIGEST = "db72251f11b33a7d69a7de709a4026a19de04f8039ad3ef1696986ba13a6d959"


def collect(path, out):
    with path.open("rb") as f:
        assert hashlib.file_digest(f, "sha256").hexdigest() == DIGEST
    seen, seen_url, docs = set(), set(), []
    for i, record in enumerate(pq.read_table(path, columns=["url", "text"]).to_pylist()):
        sample = excerpt(record["text"], True)
        url = record["url"]
        if not sample or sample in seen or url in seen_url:
            continue
        seen.add(sample)
        seen_url.add(url)
        docs.append(dict(id=str(91000000 + i), row=i, words=1000, text=sample))
    random.Random(18600).shuffle(docs)
    out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in docs[:40]))
    print(len(docs), min(40, len(docs)), hashlib.sha256(out.read_bytes()).hexdigest())


if __name__ == "__main__":
    collect(*map(Path, sys.argv[1:]))
