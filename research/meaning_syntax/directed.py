"""Directed proposal pilot. The local review path must stay outside the repository."""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import random
import resource
import time

from wassermark.meaning_syntax import syntax_edits
from .pilot import S84

S84_R2 = "c5faa4d0dbd1385d5d6ba02ecb69a13d4b608a05fb0254cd28e61d7ba37a8d0d"


def pilot(corpus, review):
    raw = corpus.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if digest not in (S84, S84_R2):
        raise ValueError("Unexpected S84 corpus")
    docs = json.loads(raw)
    if digest == S84_R2:
        docs = [dict(id=d["id"], lang=d["id"][:2], sentences=d["source"]) for d in docs]
    summary = {}
    pairs = []
    for lang in ("ru", "en"):
        start = time.process_time()
        reports, choices = [], []
        kinds = Counter()
        for doc in (d for d in docs if d["lang"] == lang):
            forms = []
            for i, sentence in enumerate(doc["sentences"]):
                edits = syntax_edits(sentence, lang)
                forms.append(1+len(edits))
                for j, edit in enumerate(edits):
                    kinds[edit.kind] += 1
                    key = f"{doc['id']}/{i}/{j}"
                    pairs.append(dict(
                        id=key, source=sentence, candidate=edit.text, kind=edit.kind, cost=edit.cost,
                        hash=hashlib.sha256(edit.text.encode()).hexdigest(),
                    ))
                    if j == 0:
                        choices.append(pairs[-1])
            reports.append(dict(
                id=doc["id"], sentences=len(forms), words=sum(len(s.split()) for s in doc["sentences"]),
                one=sum(x > 1 for x in forms), alternatives=sum(x-1 for x in forms),
                bits=math.prod(forms).bit_length() - 1,
            ))
        totals = {k:sum(r[k] for r in reports) for k in ("sentences","words","one","alternatives","bits")}
        totals["one_byte"] = sum(r["bits"] >= 8 for r in reports)
        totals["two_bytes"] = sum(r["bits"] >= 16 for r in reports)
        chosen = random.Random(8701).sample(choices, 60) if len(choices) > 60 else choices
        totals["cpu_seconds"] = round(time.process_time() - start, 3)
        summary[lang] = dict(totals=totals, kinds=dict(kinds), docs=reports,
                             review={x["id"]:x["hash"] for x in chosen})
        print(lang, totals, kinds, flush=True)
    summary["max_rss_kib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if review:
        review.write_text(json.dumps(pairs, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return summary


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("corpus", type=Path)
    cli.add_argument("result", type=Path)
    cli.add_argument("--review", type=Path)
    args = cli.parse_args()
    args.result.write_text(json.dumps(pilot(args.corpus, args.review), indent=2) + "\n", encoding="utf-8")
