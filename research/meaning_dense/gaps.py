"""Find short contiguous insertions in the Russian NMT pairs of S87."""

from __future__ import annotations

import argparse
from difflib import SequenceMatcher
from collections import Counter, defaultdict
from hashlib import file_digest
from pathlib import Path
import re

from research.meaning_lab.mine import DIGEST, TOKEN

_LEX = re.compile("[а-яё]+(?:-[а-яё]+)*")


def gap(a, b):
    """Match both boundaries. Only one insertion is permitted."""
    left, right = [TOKEN.findall(value.casefold().replace("ё", "е")) for value in (a, b)]
    reverse = len(left) > len(right)
    if reverse:
        left, right = right, left
    n = len(right) - len(left)
    if n not in (1, 2, 3) or not 5 <= len(left) <= 68:
        return
    i = next((k for k, (x, y) in enumerate(zip(left, right, strict=False)) if x != y), len(left))
    if left[i:] != right[i + n :]:
        return
    extra = right[i : i + n]
    if not all(_LEX.fullmatch(v) or v == "," for v in extra) or extra == [","]:
        return
    return " ".join(extra), left[i - 1] if i else "#", left[i] if i < len(left) else "#", reverse


def local_gaps(a, b):
    """Alternative diagnostic. Require two identical tokens on each flank."""
    u, v = [TOKEN.findall(value.casefold().replace("ё", "е")) for value in (a, b)]
    if not (6 <= min(len(u), len(v)) and max(len(u), len(v)) <= 68):
        return
    for op, i, j, k, end in SequenceMatcher(None, u, v, autojunk=False).get_opcodes():
        if op not in {"insert", "delete"} or max(j - i, end - k) > 3:
            continue
        if min(i, k, len(u) - j, len(v) - end) < 2:
            continue
        if u[i - 2 : i] != v[k - 2 : k] or u[j : j + 2] != v[end : end + 2]:
            continue
        extra = u[i:j] if op == "delete" else v[k:end]
        if all(_LEX.fullmatch(w) or w == "," for w in extra) and extra != [","]:
            yield " ".join(extra), u[i - 1], u[j], op == "delete"


def mine(source, local=False):
    import pyarrow as pa
    import pyarrow.parquet as pq

    with source.open("rb") as f:
        if file_digest(f, "sha256").hexdigest() != DIGEST:
            raise ValueError("Unexpected NMT source")
    pa.set_cpu_count(1)
    columns = ["original", "ru", "forward_entailment", "backward_entailment", "p_good"]
    stats = defaultdict(Counter)
    left = defaultdict(Counter)
    right = defaultdict(Counter)
    sides = Counter()
    for batch in pq.ParquetFile(source).iter_batches(7000, columns=columns, use_threads=False):
        for a, b, x, y, p in zip(*(z.to_pylist() for z in batch.columns), strict=True):
            if p < 0.45 or min(x, y) < 0.50 or a == b:
                continue
            for row in local_gaps(a, b) if local else [gap(a, b)]:
                if not row:
                    continue
                word, u, v, reverse = row
                stats[word]["drop" if reverse else "add"] += 1
                stats[word]["high"] += int(min(x, y) >= 0.85 and p >= 0.8)
                left[word][u] += 1
                right[word][v] += 1
                sides[(u, word, v)] += 1
    for word, c in sorted(stats.items(), key=lambda row: (-row[1]["drop"] - row[1]["add"], row[0])):
        if c["add"] + c["drop"] < 8:
            break
        print(
            word,
            c["add"],
            c["drop"],
            c["high"],
            left[word].most_common(4),
            right[word].most_common(4),
            sep="\t",
        )
    print("BOTH")
    for (u, s, v), n in sides.most_common(500):
        print(u, s, v, n, sep="\t")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("source", type=Path)
    cli.add_argument("--local", action="store_true")
    options = cli.parse_args()
    mine(options.source, options.local)
