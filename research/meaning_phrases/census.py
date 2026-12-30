"""Enumerate the two S103 pools. No phrase is supplied by a synonym resource."""
from collections import Counter, defaultdict
from functools import lru_cache
import argparse
import json
from pathlib import Path
import sqlite3

from research.meaning_constructions.evidence import SPANS, checksum

SYN = "b8ad0e2e4f90bffb496c797f115e7febc8367ca9442adb85df3b2f3414256430"
NETS = (
    ("ruwordnet.db", "sense", "584892becc590ab287aa5eb407204962f8ccb58283482fbbbe9e1a75b6d1bd53"),
    ("wikiwordnet.db", "synsets", "f4a23e66ddca2c458e834b4fe94a58df5e25bde33f0c2c5d6e008b85c242326d"),
)
FUNCTION = {"PREP", "CONJ", "PRCL", "ADVB", "PRED"}


def norm(s):
    return s.casefold().replace("ё", "е")


def dump(path, values):
    path.write_text(json.dumps(values, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")


def support(forms, folder, synonyms):
    import pyarrow.parquet as pq

    sets = defaultdict(set)
    for i, (filename, name, digest) in enumerate(NETS):
        path = folder / filename
        checksum(path, digest)
        uri = path.resolve().as_uri() + "?mode=ro&immutable=1"
        with sqlite3.connect(uri, uri=True) as db:
            db.execute("PRAGMA trusted_schema = OFF")
            for synset, lemma in db.execute("SELECT synset_id,lemma FROM " + name):
                if lemma and (word := norm(lemma)) in forms:
                    sets[word].add((i, synset))
    directed = set()
    checksum(synonyms, SYN)
    source = pq.ParquetFile(synonyms)
    for batch in source.iter_batches(2048, columns=["word", "synonyms"], use_threads=False):
        for word, others in zip(*(c.to_pylist() for c in batch.columns), strict=True):
            if word and (key := norm(word)) in forms:
                directed.update((key, norm(other)) for other in others if other and norm(other) in forms)

    def verify(u, v):
        same = {i for i, _ in sets[u] & sets[v]}
        return [int(0 in same), int(1 in same), int((u, v) in directed) + int((v, u) in directed)]

    return verify


def inventory(spans, folder, synonyms):
    from pymorphy3 import MorphAnalyzer
    morphology = MorphAnalyzer()

    @lru_cache(maxsize=40000)
    def functions(w):
        return sorted({p.tag.POS for p in morphology.parse(w)
                       if p.is_known and p.tag.POS in FUNCTION and p.score >= 0.015})

    checksum(spans, SPANS)
    records = json.loads(spans.read_bytes())
    totals = defaultdict(Counter)
    groups = []
    for u, v, a, b, h, mean in records:
        totals[u][v] += a
        totals[v][u] += b
        if min(a, b) < 1 or max(a, b) < 4 or h < 2 or mean < .66:
            continue
        multi = " " in u or " " in v
        if not multi and (not functions(u) or not functions(v)):
            continue
        groups.append((u, v, a, b, h, mean, multi))
    verify = support({w for row in groups for w in row[:2]}, folder, synonyms)
    data = []
    summary = {}
    for u, v, a, b, h, mean, multi in groups:
        baseline = min(a, b) >= 3 and max(a, b) >= 20 and h > 2 and mean > .7
        support_flags = verify(u, v)
        sources = sum(v > 0 for v in support_flags)
        ranks = [1+sum(n > totals[x][y] for n in totals[x].values()) for x, y in ((u, v), (v, u))]
        row = dict(u=u, v=v, a=a, b=b, h=h, mean=mean, multi=multi, baseline=baseline,
                   verification=support_flags, sources=sources,
                   out=[sum(totals[x].values()) for x in (u, v)], ranks=ranks)
        data.append(row)
    for name, broad in (("expanded", True), ("baseline", False)):
        for t in (True, False):
            rows = [r for r in data if r["multi"] == t and (broad or r["baseline"])]
            summary[name + ("_multi" if t else "_single")] = dict(
                pairs=len(rows), sources=dict(sorted(Counter(r["sources"] for r in rows).items())),
                mutual_top_1=sum(max(r["ranks"]) == 1 for r in rows),
                mutual_top_3=sum(max(r["ranks"]) <= 3 for r in rows),
                any_aux=sum(r["sources"] >= 1 or max(r["ranks"]) <= 3 for r in rows),
            )
    summary["all"] = len(records)
    return data, summary


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("spans", "folder", "synonyms", "output", "summary"):
        cli.add_argument(key, type=Path)
    opt = cli.parse_args()
    data, summary = inventory(opt.spans, opt.folder, opt.synonyms)
    dump(opt.output, data)
    dump(opt.summary, summary)
    print(summary)
