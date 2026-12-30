"""Measure runtime and local proposals. Keep complete source/edited text outside Git."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import resource
import random
import time

from research.meaning_constructions.pilot import S84, S84_R2, TRANSFER as DEV_UD, EXTRA
from wassermark.meaning_editor import local_edit
from wassermark.meaning_phrases import _load_profile, _search
from .census import dump

TRANSFER = "6f9e421171ac5e5b87820dc86664016e5e384babf0b3127a3fdb016b8c39108a"


def inputs(files):
    docs = []
    for path in files:
        raw = path.read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        if digest not in (S84, S84_R2, DEV_UD, EXTRA, TRANSFER):
            raise ValueError(f"Unknown input: {path}")
        for doc in json.loads(raw):
            sentences = doc["source"] if digest == S84_R2 else doc["sentences"]
            lang = doc["id"][:2] if digest == S84_R2 else doc["lang"]
            if lang != "ru":
                continue
            key = ("old_" if digest == DEV_UD else "")+doc["id"]
            docs.append(dict(id=key, sentences=sentences))
    return docs


def ablation(docs, n):
    randomizer = random.Random(10303)
    sample = []
    for doc in docs:
        rows = doc["sentences"]
        ids = sorted(randomizer.sample(range(len(rows)), min(len(rows), n)))
        sample.append(dict(id=doc["id"], sentences=[rows[i] for i in ids], indexes=ids))
    return sample


def assess(profile, docs, diagnostic, pairs):
    timings = []
    rows = []
    totals = Counter()
    begin = time.process_time()
    _load_profile(profile.resolve(), diagnostic)
    load = time.process_time()-begin
    for doc in docs:
        n = len(rows)
        counts = Counter()
        start = time.process_time()
        ids = doc.get("indexes", range(len(doc["sentences"])))
        for i, sentence in zip(ids, doc["sentences"], strict=True):
            props, stats = _search(sentence, "ru", None, profile, diagnostic=diagnostic)
            counts.update(stats)
            if stats.get("parsed"):
                counts["parsed_originals"] += 1
            for choice in props:
                e, edge = choice.edit, choice.edge
                local = local_edit(sentence, e.text, 0, e.kind, e.cost)
                if local is None:
                    counts["incompatible"] += 1
                    continue
                audit = choice.audit
                key = hashlib.sha256(e.text.encode()).hexdigest()[:12]
                rows.append(dict(id=f"{doc['id']}/{i}/{key}", doc=doc["id"], sentence=i,
                                 start=local.start, end=local.end, kind=e.kind, cost=e.cost,
                                 u=edge.source, v=edge.target, baseline=edge.raw["baseline"],
                                 multi=edge.raw["multi"], audit=audit,
                                 original=sentence, edited=e.text))
                for label in ("similar", "supported", "strict"):
                    counts[label] += audit[label]
                counts["frequency"] += edge.raw["baseline"]
        totals.update(counts)
        details = dict(id=doc["id"], n=len(doc["sentences"]), pairs=len(rows)-n,
                       words=sum(len(s.split()) for s in doc["sentences"]), counts=dict(counts),
                       seconds=round(time.process_time()-start, 3))
        if "indexes" in doc:
            details["indexes"] = doc["indexes"]
        timings.append(details)
        print(details, flush=True)
    if len(rows) != len({r["id"] for r in rows}):
        raise ValueError("Duplicate proposal IDs")
    dump(pairs, rows)
    return dict(docs=timings, totals=dict(totals), diagnostic=diagnostic,
                profile_sha256=hashlib.sha256(profile.read_bytes()).hexdigest(),
                pairs_sha256=hashlib.sha256(pairs.read_bytes()).hexdigest(),
                load_seconds=round(load, 3), seconds=round(time.process_time()-begin, 3),
                max_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("profile", "output", "pairs"):
        cli.add_argument(key, type=Path)
    cli.add_argument("corpora", type=Path, nargs="+")
    cli.add_argument("--diagnostic", action="store_true")
    cli.add_argument("--ablation", type=int)
    opt = cli.parse_args()
    docs = inputs(opt.corpora)
    if opt.ablation:
        if not opt.diagnostic:
            raise ValueError("Subsets are for ablations only")
        docs = ablation(docs, opt.ablation)
    report = assess(opt.profile, docs, opt.diagnostic, opt.pairs)
    dump(opt.output, report)
    print(report["totals"], report["seconds"])
