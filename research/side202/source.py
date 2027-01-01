"""Measure the source code alone. No edits are used to carry data in this step."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
from random import Random
from statistics import median

from wassermark import meaning_compact, meaning_message

from .samples import HERE, SOURCE_TYPES, changes, documents

WIDTHS = (16, 24, 32, 48, 64, 96)
METHODS = ("language", "full", "rank", "pointer", "hybrid")


def profile(widths):
    got = [x for x in widths if x is not None]
    return dict(
        accepted=len(got), median_accepted=median(got) if got else None,
        fit={str(b): sum(x <= b for x in got) for b in WIDTHS},
    )


def evaluate(message, book, noisy, rng):
    compact = meaning_compact.pack(message)
    full = meaning_message.pack(message)
    pointer = book.pointer(message)
    rank = book.pointer(message, rank=True)
    hybrid = book.pack(message)
    item = {
        "language": compact[1] if compact else None,
        "full": full[1] if full else None,
        "rank": rank.width if rank else None,
        "pointer": pointer.width if pointer else None,
        "hybrid": hybrid.width if hybrid else None,
        "direct": bool(hybrid and hybrid.refs),
    }
    for method, plain in ((meaning_compact, compact), (meaning_message, full)):
        if plain:
            code, width = plain
            assert method.unpack(code | rng.getrandbits(256) << width) == message
    for name, packet in (("rank", rank), ("pointer", pointer), ("hybrid", hybrid)):
        if not packet:
            continue
        ranked = name == "rank"
        width, value = packet.width, packet.value
        assert value.bit_length() <= width <= 96
        raw = value | (rng.getrandbits(256) << width)
        for word in (value, raw, value | (((1 << 256) - 1) << width)):
            assert book.unpack(word, rank=ranked) == message
        for label, (other, _) in noisy.items():
            text = other.unpack(raw, rank=ranked)
            present = other.retains(packet)
            result = "ok" if text == message else ("wrong" if text else "lost")
            if not ranked and present:
                assert result != "wrong"
            item[f"{name}_{label}"] = ("present_" if present else "absent_") + result
    return item


def summarize(rows):
    out = {"n": len(rows), "direct": sum(r["direct"] for r in rows)}
    for method in METHODS:
        out[method] = profile([r[method] for r in rows])
    matched = [r["full"] - r["hybrid"] for r in rows
               if r["full"] is not None and r["hybrid"] is not None]
    out["both"] = len(matched)
    out["median_gain_if_both"] = median(matched) if matched else None
    for label in ("one", "dozen"):
        for kind in ("rank", "pointer", "hybrid"):
            column = f"{kind}_{label}"
            out[column] = dict(Counter(r[column] for r in rows if column in r))
        pair = [r for r in rows if "rank_" + label in r and "pointer_" + label in r]
        out["paired_" + label] = dict(
            both=len(pair),
            rank=sum(r["rank_" + label].endswith("_ok") for r in pair),
            pointer=sum(r["pointer_" + label].endswith("_ok") for r in pair),
        )
    return out


def run(base):
    rng = Random(202)
    all_rows = defaultdict(list)
    by_document = {}
    for row, bank, book, samples in documents(base):
        noisy = changes(row, bank)
        doc = dict(
            dictionaries=list(map(len, book.items)),
            edits={k: count for k, (_, count) in noisy.items()},
            trials={},
        )
        for kind in SOURCE_TYPES:
            trials = [evaluate(msg, book, noisy, rng) for msg in samples[kind]]
            all_rows[kind].extend(trials)
            doc["trials"][kind] = dict(
                n=len(trials),
                fit32={k: sum(t[k] is not None and t[k] <= 32 for t in trials)
                       for k in METHODS},
                pointer_ok=sum(t.get("pointer_dozen", "").endswith("_ok") for t in trials),
                rank_ok=sum(t.get("rank_dozen", "").endswith("_ok") for t in trials),
            )
        by_document[row["id"]] = doc
        if len(by_document) % 10 == 0:
            print(len(by_document))
    summary = {k: summarize(v) for k, v in all_rows.items()}
    for kind, r in summary.items():
        fit32 = [r[name]["fit"]["32"] for name in METHODS]
        print(kind, r["n"], fit32, r["pointer_dozen"], r["paired_dozen"])
    result = dict(
        full_sha256=sha256(Path(meaning_message.__file__).read_bytes()).hexdigest(),
        summary=summary, documents=by_document,
    )
    (HERE / "source.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("base", type=Path)
    run(parser.parse_args().base)
