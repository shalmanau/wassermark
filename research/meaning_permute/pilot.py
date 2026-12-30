"""Generate full S90 lattices in scratch space and text-free reports."""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import resource
import time

from research.meaning_syntax.pilot import S84
from wassermark.meaning_permute import search

FRESH = "b40f05f01f1009fc2f2ca2a83a50e5731ec301b7fe85978a51d0a90eaabbfcc4"


def dump(path, values):
    path.write_text(json.dumps(values, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def measure(docs, target, pairs):
    report = {}
    data = []
    for lang in ("ru", "en"):
        start = time.process_time()
        counts = Counter()
        grouped = []
        for doc in (d for d in docs if d["lang"] == lang):
            rows = []
            for i, sentence in enumerate(doc["sentences"]):
                result = search(sentence, lang)
                rows.append(dict(raw=result.proposed, parsed=result.parsed,
                                 exact=result.exact, accepted=result.accepted, kept=len(result.edits)))
                for j, edit in enumerate(result.edits):
                    counts[edit.kind] += 1
                    data.append({"id":f"{doc['id']}/{i}/{j}", "doc":doc["id"], "sentence":i,
                                 "rank":j, "from":sentence, "to":edit.text, "kind":edit.kind, "cost":edit.cost})
            metrics = {k:dict(n=sum(r[k] for r in rows), sentences=sum(r[k]>0 for r in rows),
                              bits=round(sum(math.log2(1+r[k]) for r in rows),3)) for k in rows[0]}
            grouped.append(dict(id=doc["id"], n=len(rows), words=sum(len(t.split()) for t in doc["sentences"]),
                                **metrics))
            print(doc["id"], len(rows), metrics["raw"]["n"], metrics["kept"], flush=True)
        summary = {k:dict(n=sum(r[k]["n"] for r in grouped), sentences=sum(r[k]["sentences"] for r in grouped),
                          at_least_18=sum(r[k]["bits"]>=18 for r in grouped)) for k in ("raw","parsed","exact","accepted","kept")}
        report[lang] = dict(docs=grouped, counts=summary, kinds=dict(counts),
                            seconds=round(time.process_time()-start,3))
        print(lang, summary, flush=True)
        dump(pairs, data)
    report["max_rss_kib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    report["pairs_sha256"] = hashlib.sha256(pairs.read_bytes()).hexdigest()
    dump(target, report)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("corpus", type=Path)
    cli.add_argument("target", type=Path)
    cli.add_argument("pairs", type=Path)
    args = cli.parse_args()
    raw = args.corpus.read_bytes()
    if hashlib.sha256(raw).hexdigest() not in (S84, FRESH):
        raise ValueError("unexpected corpus")
    measure(json.loads(raw), args.target, args.pairs)
