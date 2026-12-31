"""Gazeta validation passages. The same length, script and punctuation rules as Wikipedia."""

from hashlib import file_digest
import json
from pathlib import Path
import random
import sys
import pyarrow.parquet as pq

from .dataset import excerpt


def sample(path, dest):
    meta = json.loads((Path(__file__).parents[1] / "transfer_s66/sources.json").read_bytes())[
        "gazeta"
    ]
    with path.open("rb") as f:
        assert file_digest(f, "sha256").hexdigest() == meta["sha256"]
    rows = []
    for i, d in enumerate(pq.read_table(path, columns=["title", "text", "url"]).to_pylist()):
        s = excerpt(d["text"], True)
        if s:
            rows.append(
                dict(
                    id=str(90000000 + i), title=d["title"], url=d["url"], row=i, words=1000, text=s
                )
            )
    random.Random(1590).shuffle(rows)
    dest.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows[:24]))
    print(len(rows), "eligible, used", min(24, len(rows)))


if __name__ == "__main__":
    sample(*map(Path, sys.argv[1:3]))
