"""Count S96 increments over both pre-existing writers on all source segments."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import resource
import time

from research.meaning_permute.pilot import dump
from research.meaning_syntax.pilot import S84
from research.meaning_syntax.directed import S84_R2
from wassermark.meaning_constructions import construction_edits
from wassermark.meaning_editor import local_edit
from wassermark.meaning_syntax import syntax_edits
from wassermark.meaning_permute import permutations

TRANSFER = "917b666912aaa4e46b597ed2d68dc5fa379faa9410ea95d19fc9d0d56afe6152"
EXTRA = "907b9f85b2d307f47d327d3dbc6f89f36d0581e07e6222240d050d5cfcfedf6a"


def pilot(docs, pairs, blind):
    data = []
    details = []
    counts = Counter()
    start = time.process_time()
    for doc in docs:
        if doc["lang"] != "ru":
            continue
        n = len(data)
        for i, text in enumerate(doc["sentences"]):
            props = construction_edits(text)
            if not props:
                continue
            known = {q.text for q in (*syntax_edits(text), *permutations(text))}
            counts["proposed"] += len(props)
            for q in props:
                if q.text in known:
                    counts["overlap"] += 1
                    continue
                e = local_edit(text, q.text, 0, q.kind, q.cost)
                if e is None:
                    counts["incompatible"] += 1
                    continue
                data.append(dict(id=f"{doc['id']}/{i}/{len(data)-n}", doc=doc["id"], sentence=i,
                                 start=e.start, end=e.end, kind=e.kind, cost=e.cost,
                                 original=text, edited=q.text))
        details.append(dict(id=doc["id"], n=len(doc["sentences"]), pairs=len(data)-n,
                            words=sum(len(s.split()) for s in doc["sentences"]),
                            line_indexes=doc.get("line_indexes")))
        print(doc["id"], details[-1]["pairs"], details[-1]["words"], flush=True)
    dump(pairs, data)
    sample = list(data)
    random.Random(9601).shuffle(sample)
    dump(blind, [{"number":i+1, "original":r["original"], "edited":r["edited"]} for i,r in enumerate(sample)])
    return dict(docs=details, seconds=round(time.process_time()-start, 3),
                max_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                counts=dict(counts), pairs_sha256=hashlib.sha256(pairs.read_bytes()).hexdigest())


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("corpus", "output", "pairs", "blind"):
        cli.add_argument(name, type=Path)
    opt = cli.parse_args()
    raw = opt.corpus.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if digest not in (S84, S84_R2, TRANSFER, EXTRA):
        raise ValueError("Unknown corpus")
    docs = json.loads(raw)
    if digest == S84_R2:
        docs = [dict(id=d["id"], lang=d["id"][:2], sentences=d["source"]) for d in docs]
    report = pilot(docs, opt.pairs, opt.blind)
    dump(opt.output, report)
    print(report["counts"], report["seconds"])
