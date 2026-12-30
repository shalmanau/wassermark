"""Preserve old readings. Quantify extra writes, ambiguous results and pilot variance."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
from time import process_time

from .sources import KEYS, VOCAB, sources
from .verify import attacks
from wassermark import meaning_text as old
from wassermark import meaning_short_compat as compat
from wassermark import meaning_short_repair as short
from wassermark.word_payload import BinaryBasis


def desc(text, profile, message):
    problem = profile.problem if isinstance(profile, compat._Extra) else None
    if problem is None:
        return None
    packet = problem(text.edits, message)
    if packet is None:
        return None
    _, deltas, target, width = packet
    basis = BinaryBasis()
    for i, d in enumerate(deltas):
        basis.add(d, i)
    return dict(width=width, sites=len(deltas), rank=basis.rank, in_span=int(not basis.reduce(target)[0]))


def inspect_branch(doc, key, message, check_old):
    p = old._pieces(doc.text)
    limits = compat.budget(p.n)
    if limits is None:
        return {}
    profile = compat._Extra(p, key, limits)
    result = desc(doc, profile, message)
    if result is None or not result["in_span"]:
        return result or {}
    start = process_time()
    packet = compat.encode_extra(doc.text, message, doc.edits, key=key)
    if not packet:
        result.update(success=False)
        return result
    assert compat.certified(packet.text, message, key=key)
    reading = compat.decode(packet.text, key=key)
    assert reading.status == "ok" and reading.message == message and reading.records[0].protected
    result.update(success=True, selected=[doc.edits.index(e) for e in packet.edits],
                  price=round(sum(e.cost for e in packet.edits), 4),
                  digest=sha256(packet.text.encode()).hexdigest())
    if check_old:
        result["certified_ms"] = round((process_time()-start)*1000, 3)
        legacy = old._Profile(old._pieces(packet.text), True, key)
        original = legacy.value()
        hits = 0
        for i in range(legacy.n):
            for d in range(1 if i else 0, old.MASK+1):
                damaged = original ^ legacy._symbol(i, d)
                legacy.value = lambda: damaged
                seen = legacy.read()
                if seen:
                    assert seen.message == message
                    hits += 1
        result.update(legacy_trials=1+old.MASK*p.n, legacy_equal=hits)
    return result


def all_words(text):
    p = old._pieces(text)
    for i, word in enumerate(p.tokens):
        other = "новое" if len(word) < 4 else "их"
        yield "every_word", text[:p.starts[i]] + other + text[p.ends[i]:]


def verify_all(packet, key, message, full):
    stats = Counter()
    seen = []
    measurements = []
    for tests in [attacks(packet)] + ([all_words(packet)] if full else []):
        for kind, damaged in tests:
            start = process_time()
            reading = compat.decode(damaged, key=key)
            measurements.append((process_time()-start)*1000)
            assert message in reading.messages and reading.records[0].protected
            stats[kind] += 1
            stats[kind+"_corrected"] += int(reading.records[0].corrected)
            if reading.status == "ambiguous":
                stats[kind+"_ambiguous"] += 1
                seen.append([kind, stats[kind]-1])
    return dict(stats=stats, ambiguous=seen, median_ms=round(median(measurements), 3),
                p95_ms=round(sorted(measurements)[int(len(measurements)*.95)], 3))


def measure(run, doc, full):
    with (run/(doc.family+".csv")).open() as stream:
        index = {(int(r["key"]),r["scheme"]):r for r in csv.DictReader(stream)
                 if r["doc"] == doc.label}
    p = old._pieces(doc.text)
    summary = dict(family=doc.family, doc=doc.label, n=p.n, budget=None, rows=[])
    if limits := compat.budget(p.n):
        summary["budget"] = dict(check=limits.check, suffix=limits.suffix)
    for i, key in enumerate(KEYS):
        for message in ("h", "hu"):
            legacy = bool(int(index[i,"q6"][message+"_success"]))
            row = dict(key=i, message=message, legacy=legacy)
            if not legacy:
                alt = inspect_branch(doc, key, message, True)
                row["extra"] = alt
                if alt.get("success"):
                    rendered = old.apply(doc.text, [doc.edits[k] for k in alt["selected"]])
                    detailed = bool(full and doc.label == "wiki-4339325" and doc.family == "fast")
                    row["verify"] = verify_all(rendered, key, message, detailed)
            row["protected"] = legacy or row["extra"].get("success", False)
            summary["rows"].append(row)
    return summary


def holdout(doc):
    records = []
    names = ("long4", "short4", "lengths", "lexical", "order4", "orderfit", "binary", "poly1")
    for j in range(128):
        key = old.SEED+b"/s104-holdout-"+str(j).encode()
        row = dict(key=j)
        for scheme in names:
            packet = short.encode(doc.text, "h", doc.edits, key=key, scheme=scheme, protect=True,
                                  vocabulary=VOCAB)
            if packet:
                row[scheme] = len(packet.edits)
                if scheme == "long4":
                    row["first_certified"] = compat.certified(packet.text, "h", key=key)
        result = inspect_branch(doc, key, "h", False)
        row["rank"] = result["rank"]
        row["in_span"] = result["in_span"]
        if result.get("success"):
            row["certified"] = len(result["selected"])
        records.append(row)
    summary = {k:sum(bool(r.get(k)) for r in records)
               for k in (*names, "in_span", "first_certified", "certified")}
    return dict(label=doc.label, summary=summary, records=records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("runs", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--family", choices=("fast", "bank3", "bank3_long"), default="fast")
    parser.add_argument("--holdout", action="store_true")
    parser.add_argument("--full", action="store_true")
    args = parser.parse_args()
    reports = []
    for doc in sources(args.root, (args.family,)):
        if args.holdout:
            if doc.label == "wiki-4339325":
                result = holdout(doc)
                print(result["summary"], flush=True)
                reports.append(result)
            continue
        result = measure(args.runs, doc, args.full)
        print(doc.label, Counter(r["message"] for r in result["rows"] if r["protected"]),
              [r.get("verify", {}).get("stats") for r in result["rows"] if "verify" in r], flush=True)
        reports.append(result)
    args.output.write_text(json.dumps(reports, indent=2)+"\n")


if __name__ == "__main__":
    main()
