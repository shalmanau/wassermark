"""Measure the paired contribution of S165 on the same cached S154 proposals."""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
from statistics import median
import sys
import time

from research.meaning_values.pilot import SOURCES, corpus
from wassermark import meaning_native, meaning_values
from wassermark.meaning_boundary import columns
from wassermark.meaning_select import capacity
from wassermark.meaning_syntax import _load, _morphology, parse_session
from wassermark.meaning_text import Edit, SEED, WIDTH, _Profile, _pieces, apply, words


def census(profile, bank):
    variants, _ = columns(profile, bank, WIDTH)
    stop, positions = -1, 0
    for v in sorted(variants, key=lambda x: (x.end, x.start)):
        if v.start >= stop:
            stop = v.end
            positions += 1
    return positions, capacity(variants)


def evaluate(text, message, bank):
    packet = meaning_native.write(text, message, bank)
    if packet is None:
        return None
    assert apply(text, packet.edits) == packet.text
    result = meaning_native.read(packet.text)
    assert result.message == message and not result.tentative and not result.corrected
    return packet


def document(row, pools, folder, trials, audit, source):
    text = row["text"]
    base = [Edit(**e) for pool in pools.values() for e in pool]
    keys = {meaning_native._span_key(text, v) for v in base}
    with parse_session():
        start = time.perf_counter()
        proposals = meaning_values.edits(text, folder)
        first = time.perf_counter() - start
        start = time.perf_counter()
        assert proposals == meaning_values.edits(text, folder)
        cached = time.perf_counter() - start
    for e in proposals:
        assert meaning_values.equivalent(text[e.start : e.end], e.text, e.kind)
    new = [e for e in proposals if meaning_native._span_key(text, e) not in keys]
    before = meaning_native.prepare(text, base)
    after = meaning_native.prepare(text, [*base, *proposals]) if proposals else before
    kept = [e for e in after if e.kind.startswith("values-")]
    report = {
        "words": len(words(text)),
        "initial": len(proposals),
        "novel": len(new),
        "kept": len(kept),
        "kinds": Counter(e.kind for e in kept),
        "first_seconds": round(first, 5),
        "cached_seconds": round(cached, 5),
    }
    profile = _Profile(_pieces(text), False, SEED)
    prior, potential = census(profile, before)
    total, extended = census(profile, after)
    report.update(
        positions=prior,
        extra_positions=total - prior,
        log2_paths=round(potential, 5),
        extra_bits=round(extended - potential, 5),
    )
    selected = set()
    base_effects = {meaning_native._span_key(text, v) for v in before}
    outcomes = []
    for k in range(trials):
        message = random.Random(154000 + int(row["id"]) + k).randbytes(4).hex()
        old = evaluate(text, message, before)
        new_packet = evaluate(text, message, after) if before != after else old
        new_effects = (
            [e for e in new_packet.edits if meaning_native._span_key(text, e) not in base_effects]
            if new_packet
            else []
        )
        outcomes.append(
            {
                "base": int(old is not None),
                "extended": int(new_packet is not None),
                "uses": len(new_effects),
                "composite": sum(not e.kind.startswith("values-") for e in new_effects),
            }
        )
        if new_packet and k == 0:
            selected = {
                (e.start, e.end, e.text) for e in new_packet.edits if e.kind.startswith("values-")
            }
        if audit and new_effects:
            shift = 0
            for e in new_packet.edits:
                pos = e.start + shift
                end = pos + len(e.text)
                if e in new_effects:
                    assert new_packet.text[pos:end] == e.text
                    print(
                        json.dumps(
                            {
                                "trial": k,
                                "source": source,
                                "id": row["id"],
                                "kind": e.kind,
                                "window": new_packet.text[max(pos - 100, 0) : pos]
                                + "["
                                + text[e.start : e.end]
                                + " → "
                                + e.text
                                + "]"
                                + new_packet.text[end : end + 100],
                            },
                            ensure_ascii=False,
                        ),
                        file=audit,
                    )
                shift += len(e.text) - (e.end - e.start)
    report["trials"] = outcomes
    if audit:
        for e in proposals:
            print(
                json.dumps(
                    {
                        "source": source,
                        "id": row["id"],
                        "kind": e.kind,
                        "start": e.start,
                        "in_raw0": (e.start, e.end, e.text) in selected,
                        "window": text[max(e.start - 100, 0) : e.start]
                        + "["
                        + text[e.start : e.end]
                        + " → "
                        + e.text
                        + "]"
                        + text[e.end : e.end + 100],
                    },
                    ensure_ascii=False,
                ),
                file=audit,
            )
    return report


def summarize(rows, trials):
    result = {
        "n": len(rows),
        "kinds": sum((r["kinds"] for r in rows), Counter()),
        "with_added_positions": sum(r["extra_positions"] > 0 for r in rows),
        "with_added_bits": sum(r["extra_bits"] > 0 for r in rows),
    }
    for key in (
        "words",
        "initial",
        "novel",
        "kept",
        "positions",
        "extra_positions",
        "log2_paths",
        "extra_bits",
        "first_seconds",
        "cached_seconds",
    ):
        x = [r[key] for r in rows]
        result[key] = {"sum": round(sum(x), 5), "median": round(median(x), 5)}
    result["verified"] = []
    for k in range(trials):
        x = [r["trials"][k] for r in rows]
        result["verified"].append(
            {
                "trial": f"raw{k}",
                "base": sum(z["base"] for z in x),
                "extended": sum(z["extended"] for z in x),
                "gains": sum(z["extended"] > z["base"] for z in x),
                "losses": sum(z["extended"] < z["base"] for z in x),
                "with_S165": sum(z["uses"] > 0 for z in x),
                "S165_edits": sum(z["uses"] for z in x),
                "S165_composites": sum(z["composite"] for z in x),
            }
        )
    return result


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def run(root, folder, trials, audit):
    _load("ru", (folder / "parser").resolve())
    _morphology()
    rows = {src: [] for src in SOURCES}
    sums = {src: hashlib.sha256() for src in SOURCES}
    for source, row, bank in corpus(root):
        summaries = rows[source]
        sums[source].update((root / SOURCES[source] / f"{row['id']}.bank").read_bytes())
        report = document(row, bank, folder, trials, audit, source)
        summaries.append(report)
        print(
            source,
            len(summaries),
            report["kept"],
            report["extra_bits"],
            report["trials"],
            file=sys.stderr,
            flush=True,
        )
    stats = {source: summarize(samples, trials) for source, samples in rows.items()}
    for source in SOURCES:
        stats[source]["source_sha256"] = sha(root / (source + ".jsonl"))
        stats[source]["banks_sha256"] = sums[source].hexdigest()
    stats["all"] = summarize([r for group in rows.values() for r in group], trials)
    stats["script_sha256"] = sha(__file__)
    stats["writer_sha256"] = sha(meaning_native.__file__)
    stats["values_sha256"] = sha(meaning_values.__file__)
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("--models", type=Path)
    parser.add_argument("--audit", type=Path, help="Local-only UTF-8 snippets. Keep outside Git.")
    parser.add_argument("--trials", type=int, default=3, choices=(0, 1, 3))
    args = parser.parse_args()
    folder = args.models or args.data / "runtime"
    if args.audit:
        with args.audit.open("x", encoding="utf-8") as audit:
            result = run(args.data, folder, args.trials, audit)
    else:
        result = run(args.data, folder, args.trials, None)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
