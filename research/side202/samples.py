"""Fixed development tasks, sampled *before* encoding independently of success."""

from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path
from random import Random

from research.communication194.geometry import records
from wassermark.meaning_text import apply

from .codec import Book, CAPITAL, EXCERPT, NUMBER, WORD

HERE = Path(__file__).parent
SOURCE = "0e03a526a07cb0e56820664a92f5a1ab163b0b0d8c060465f32cf6bbebd11c57"
SOURCE_TYPES = ("title", "next_title", "number", "capital", "word", "excerpt", "pair")


def examples(row, other, book):
    did = row["id"]
    nums = sorted(book.items[NUMBER])
    caps = sorted(book.items[CAPITAL])
    pools = dict(
        number=nums, capital=caps,
        word=sorted(w for w in book.items[WORD] if sum(c.isalpha() for c in w) >= 5),
        excerpt=sorted(book.items[EXCERPT]),
    )
    out = {"title": [row["title"]], "next_title": [other]}
    for kind, pool in pools.items():
        rng = Random(f"S202:{did}:{kind}")
        out[kind] = rng.sample(pool, min(len(pool), 8))
    # Uniform sample without replacement from the full Cartesian product.
    size = len(nums) * len(caps)
    rng = Random(f"S202:{did}:pair")
    out["pair"] = [
        caps[i // len(nums)] + " / " + nums[i % len(nums)]
        for i in rng.sample(range(size), min(size, 8))
    ]
    return out


def documents(base):
    src = base / "independent.jsonl"
    assert sha256(src.read_bytes()).hexdigest() == SOURCE
    titles = [json.loads(line)["title"] for line in src.read_text().splitlines()]
    assert len(titles) == 40
    for i, (row, bank) in enumerate(records(src, base / "indFinal")):
        book = Book(row["text"])
        samples = examples(row, titles[(i + 1) % len(titles)], book)
        yield row, bank, book, samples


def extra_edits(did, bank, fixed=(), n=12):
    pool = list(bank)
    Random(f"S202:{did}:edits").shuffle(pool)
    accepted = []
    for edit in pool:
        if all(edit.end <= c.start or c.end <= edit.start for c in (*fixed, *accepted)):
            accepted.append(edit)
            if len(accepted) >= n:
                break
    return accepted


def changes(row, bank):
    edits = extra_edits(row["id"], bank)
    return {
        label: (Book(apply(row["text"], chosen)), len(chosen))
        for label, chosen in (("one", edits[:1]), ("dozen", edits))
    }
