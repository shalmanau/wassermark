"""Re-read both fixed S117 corpora. Save only aggregate counts and row numbers."""

from collections import Counter
import json
from hashlib import file_digest, sha256
from pathlib import Path
import sys

from research.meaning_length.select import SECOND
from research.meaning_studio.negatives import documents, wilson
from wassermark.meaning_bag import read, reconcile
from wassermark.meaning_protocol import Conflict
from wassermark.meaning_sparse import Found
from wassermark.meaning_text import SEED, words

from .channel import Hex
from .rank import HERE


def russian(path):
    """Same selection as S117, with the Parquet worker pool explicitly disabled."""
    import pyarrow.parquet as pq

    with path.open("rb") as stream:
        assert file_digest(stream, "sha256").hexdigest() == SECOND
    excluded = json.loads((HERE.parent / "meaning_length/index.json").read_bytes())
    banned = {row["id"] for row in excluded}
    urls, hashes = set(), set()
    for k, batch in enumerate(pq.ParquetFile(path).iter_batches(1024, use_threads=False)):
        for i, row in enumerate(batch.to_pylist(), 1024 * k):
            if "wiki-" + row["id"] in banned or row["url"] in urls:
                continue
            text = row["text"].strip()
            if len(text) > 30_000:
                continue
            tokens = words(text)
            if len(tokens) < 80:
                continue
            digest = sha256(" ".join(tokens).encode()).digest()
            if digest in hashes:
                continue
            urls.add(row["url"])
            hashes.add(digest)
            yield i, "ru", text, len(tokens)
            if len(hashes) == 15_000:
                return
    raise ValueError("short control corpus")


def kind(result):
    if isinstance(result, Conflict):
        return "conflict"
    return result.method if result else "absent"


def statistics(rows):
    n = sum(rows.values())
    weak = rows["C"] + rows["D-short"]
    strong = n - rows["absent"] - rows["conflict"] - weak
    return dict(by_method=dict(sorted(rows.items())), strong=strong, any=strong + weak,
                strong_wilson95=wilson(strong / n, n),
                any_wilson95=wilson((strong + weak) / n, n))


def measure(codec, label, path):
    control = json.loads((HERE.parent / "meaning_protocol" / (label + ".json")).read_bytes())[0]
    assert control["key"] == SEED.decode()
    previous = {i: method for i, _, _, method in control["positives"]}
    old, new = Counter(), Counter()
    seen, changes = [], []
    total_words = 0
    source = russian if label == "russian" else documents
    for i, _, text, size in source(path):
        total_words += size
        first = read(text)
        assert kind(first) == previous.get(i, "absent"), (label, i, kind(first))
        extra = codec.read(text)
        if extra:
            seen.append([i, extra.flips])
            second = reconcile(first, [Found(extra.message, "H1", bool(extra.flips))])
            assert second == codec.combined(text)
        else:
            second = first
        old[kind(first)] += 1
        new[kind(second)] += 1
        if first != second:
            changes.append([i, kind(first), kind(second)])
        if sum(old.values()) % 2500 == 0:
            print(label, sum(old.values()), len(seen), flush=True)
    ref = control["stats"]["all"]
    n = sum(old.values())
    assert (n, total_words) == (ref["n"], ref["words"])
    assert (statistics(old)["strong"], statistics(old)["any"]) == (ref["strong"], ref["any"])
    return dict(n=n, words=total_words, h1_rows=seen, h1_wilson95=wilson(len(seen) / n, n),
                changed_rows=changes, previous=statistics(old), combined=statistics(new))


if __name__ == "__main__":
    alternate = sys.argv[1:2] == ["--alternate"]
    length = 248 if alternate else json.loads((HERE / "rank.json").read_bytes())["selected"]
    output = "negative_248.json" if alternate else "negative.json"
    codec = Hex(length)
    result = dict(length=length)
    for label, file in zip(("news", "russian"), sys.argv[1 + int(alternate):], strict=True):
        result[label] = measure(codec, label, Path(file))
        print(label, result[label], flush=True)
    (HERE / output).write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
