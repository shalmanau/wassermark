"""Reconcile the shuffled review with the edit indices. Never publish source text."""
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import sys

from research.meaning_subject.bench import save

HERE = Path(__file__).parent
CRITERIA = ("grammar", "natural", "coherence")


def load(path):
    return json.loads(path.read_text())


def scores(row):
    return [row[name] for name in CRITERIA]


def identity(prop):
    return prop["start"], prop["end"], prop["kind"], prop["digest"]


def read_review(private, rating):
    records = load(rating)
    key = load(private/"key_pairs.json")
    assert set(records["pairs"]) == set(key) and len(key) == 74
    pairs = {}
    for code, idx in sorted(key.items()):
        r = records["pairs"][code]
        src = idx["original"]
        other = "second" if src == "first" else "first"
        pairs[code] = {"doc": idx["doc"], "index": idx["index"], "kind": idx["kind"],
                       "facts": r["facts"], "roles": r["roles"],
                       "original": scores(r[src]), "edited": scores(r[other])}
    passages = {}
    key = load(private/"key_passages.json")
    assert set(records["passages"]) == set(key) and len(key) == 18
    for code, refs in sorted(key.items()):
        r = records["passages"][code]
        passages[code] = dict(roles=r["roles"], scores=scores(r),
                              refs=[{k: row[k] for k in ("doc", "mode", "message", "key") if k in row}
                                    for row in refs])
    return {"review_sha256": sha256(rating.read_bytes()).hexdigest(),
            "criteria": list(CRITERIA), "pairs": pairs, "passages": passages}


def compare(review):
    raw = load(HERE/"raw.json")["rows"]
    lookup = {(r["id"], i): identity(e) for r in raw for i, e in enumerate(r["variants"])}
    ratings = {(r["doc"], lookup[r["doc"], r["index"]]): r
               for r in review["pairs"].values()}
    assert len(lookup) == len(ratings)
    for mode in ("raw", "cost", "primary"):
        rows = load(HERE/(mode+".json"))["rows"]
        stats = defaultdict(Counter)
        for doc in rows:
            own = [ratings[doc["id"], identity(e)] for e in doc["variants"]]
            all_edits = doc["writes"]["joint"]
            for row in own:
                a, b = row["original"], row["edited"]
                s = dict(n=1, facts1=int(row["facts"] == 1), roles1=int(row["roles"] == 1),
                         worse=int(b[1] < a[1]), improve=int(b[1] > a[1]),
                         worse_grammar=int(b[0] < a[0]), worse_coherence=int(b[2] < a[2]),
                         clean=int(b[1] == 2), severe=int(b[1] == 0))
                stats["pairs"].update(s)
                stats[row["kind"]].update(s)
            if doc["group"] != "profile":
                continue
            # The compact and safe writers index the original joint list.
            # The first portion belongs to the bank, the suffix is S108.
            for row in all_edits:
                message = row["message"]
                counter = stats[message]
                counter.update(n=1, protected=int(row["protected"]), changes=len(row["selected"]),
                               subject=row["subject"], cost=round(100*row["cost"]))
                if row["subject"]:
                    bank_size = doc["bank_count"]
                    own_ids = [i-bank_size for i in row["selected"] if i >= bank_size]
                    assert len(own_ids) == row["subject"]
                    count = sum(own[i]["edited"][1] < own[i]["original"][1] for i in own_ids)
                    counter.update(worse=count, packets_with_worse=int(bool(count)))
        print(mode)
        for kind, counts in stats.items():
            print("  ", kind, {k: v for k, v in counts.items() if v})


if __name__ == "__main__":
    path = HERE/"scores.json"
    if len(sys.argv) > 1:
        save(path, read_review(Path(sys.argv[1]), Path(sys.argv[2])))
    compare(load(path))
