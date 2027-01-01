"""Message-independent upper bound on the share of reachable payloads."""

from collections import Counter
import argparse
from hashlib import sha256
import json
from pathlib import Path

from research.holdout198.cache import documents, fetch
from research.holdout198.study import EVAL_HASH
from wassermark.meaning_native import prepare, safe_bank
from wassermark.word_payload import BinaryBasis

from .codec import PROFILES
from .study import LENGTHS, SPLITS


def coverage(origin, steps, check):
    """Exact cardinality in the linear relaxation, or zero if inconsistent."""
    full = BinaryBasis()
    low = BinaryBasis()
    low_mask = (1 << check) - 1
    mask = (1 << (check + 16)) - 1
    for i, step in enumerate(steps):
        full.add(step & mask, i)
        low.add(step & low_mask, i)
    if low.reduce(origin & low_mask)[0]:
        return 0
    return 1 << (full.rank - low.rank)


def run(root, output, split):
    start, stop = SPLITS[split]
    source = root / "test.jsonl"
    assert sha256(source.read_bytes()).hexdigest() == EVAL_HASH
    trials = {
        (r["index"], r["n"]): r
        for r in map(json.loads, (output / (split + ".jsonl")).read_text().splitlines())
    }
    hist = {n: {p.name: Counter() for p in PROFILES} for n in LENGTHS}
    for i, did, n, text in documents(source, start, stop, LENGTHS):
        raw, _ = fetch(root / "cache" / str(n) / (did + ".json"), text)
        bank = safe_bank(text, prepare(text, raw))
        for p in PROFILES:
            stored = trials[i, n][p.name]
            state = p.geometry(text, bank)
            if state is None:
                # The sender requires a nonempty bank before searching.
                assert stored["outside"] is None and stored["clean"] == "refused"
                hist[n][p.name][0] += 1
                continue
            origin, buckets = state
            steps = (p.project(op.step, 1) for row in buckets for op in row)
            size = coverage(p.project(origin, 1), steps, p.width(1) - 16)
            assert size or stored["outside"]
            assert size < 65536 or not stored["outside"]
            assert not stored["blocked"] or size == 0
            hist[n][p.name][size] += 1
    result = {}
    for n, items in hist.items():
        group = result[n] = {}
        for name, counts in items.items():
            assert counts.total() == stop - start
            group[name] = dict(
                zero=counts[0],
                full=counts[65536],
                fraction=sum(k * v for k, v in counts.items()) / (65536 * counts.total()),
                histogram=dict(sorted(counts.items())),
            )
    (output / (split + "-span.json")).write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("split", choices=SPLITS)
    run(**vars(parser.parse_args()))
