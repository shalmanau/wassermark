"""Measure syntax capacity and inversion on the complete S84 corpus.

The optional review file contains original public sentences. Keep it outside Git.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import random
import resource
import time

from wassermark.meaning_syntax import analyze_syntax, syntax_options

S84 = "d53e92f41a26ff8cd63d73cbdd3d7e1db2541a4104bdd99397a57e4d76b055c5"
STAGES = ("proposed", "equivalent", "options")


def measure(document, pairs):
    rows, differences = [], []
    sentences = document["sentences"]
    lang = document["lang"]
    for i, original in enumerate(sentences):
        result = analyze_syntax(original, lang)
        rows.append([len(getattr(result, stage)) for stage in STAGES])
        for j, candidate in enumerate(result.options):
            if candidate == original:
                continue
            key = f"{document['id']}/{i}/{j}"
            if syntax_options(candidate, lang) != result.options:
                differences.append(key)
            pairs.append(dict(
                id=key, source=original, candidate=candidate,
                context=sentences[max(0, i - 1):i] + sentences[i+1:i+2],
                hash=hashlib.sha256(candidate.encode()).hexdigest(),
            ))
    metrics = {}
    for stage, counts in zip(STAGES, zip(*rows, strict=True), strict=True):
        metrics[stage] = dict(
            sentences=sum(x > 1 for x in counts), alternatives=sum(x - 1 for x in counts),
            bits=math.prod(counts).bit_length() - 1,
        )
    return dict(id=document["id"], sentences=len(sentences),
                words=sum(len(s.split()) for s in sentences), differences=differences, **metrics)


def pilot(corpus, review):
    raw = corpus.read_bytes()
    if hashlib.sha256(raw).hexdigest() != S84:
        raise ValueError("Unexpected S84 corpus")
    docs = json.loads(raw)
    summary = {}
    sample = []
    for lang in ("ru", "en"):
        start = time.process_time()
        pairs = []
        reports = [measure(doc, pairs) for doc in docs if doc["lang"] == lang]
        totals = dict(sentences=sum(r["sentences"] for r in reports), words=sum(r["words"] for r in reports))
        for stage in STAGES:
            totals[stage] = {k: sum(r[stage][k] for r in reports) for k in ("sentences", "alternatives", "bits")}
            totals[stage]["one_byte"] = sum(r[stage]["bits"] >= 8 for r in reports)
            totals[stage]["two_bytes"] = sum(r[stage]["bits"] >= 16 for r in reports)
        chosen = random.Random(8701).sample(pairs, 60) if len(pairs) > 60 else pairs
        sample.extend(chosen)
        totals["reader_errors"] = sum(len(r["differences"]) for r in reports)
        totals["review_count"] = len(chosen)
        totals["cpu_seconds"] = round(time.process_time() - start, 3)
        summary[lang] = dict(totals=totals, docs=reports)
        print(lang, totals, flush=True)
    summary["max_rss_kib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    summary["review"] = {p["id"]: p["hash"] for p in sample}
    if review:
        review.write_text(json.dumps(sample, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return summary


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("corpus", type=Path)
    cli.add_argument("result", type=Path)
    cli.add_argument("--review", type=Path)
    args = cli.parse_args()
    args.result.write_text(json.dumps(pilot(args.corpus, args.review), indent=2) + "\n", encoding="utf-8")
