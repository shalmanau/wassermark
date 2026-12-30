"""Generate one anonymous review queue for the union of two sets of edits."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys

from .review import read
from .train import dump


def merge(folder, work, name, tags):
    merged = {}
    docs = None
    manifests = {}
    for tag in tags:
        pilot = folder/(tag+".json")
        data = json.loads(pilot.read_bytes())
        manifests[tag] = sha256(pilot.read_bytes()).hexdigest()
        source = [{k:v for k,v in d.items() if k in ("id", "family", "sentences", "words")}
                  for d in data["docs"]]
        if docs is not None and docs != source:
            raise ValueError("Mismatched sources")
        docs = source
        for row in read(work/(tag+".json"),pilot):
            key = row["id"]
            if key not in merged:
                merged[key] = dict(row, votes={})
            selected = merged[key]
            if any(row[k]!=selected[k] for k in ("from", "to", "doc", "sentence", "start", "end")):
                raise ValueError("Mismatched proposal")
            selected["votes"][tag] = row["audit"].get("status")
            if row["cost"] < selected["cost"]:
                selected.update(cost=row["cost"], kind=row["kind"], audit=row["audit"])
    rows = list(merged.values())
    counts = Counter(r["doc"] for r in rows)
    for doc in docs:
        doc["n"] = counts[doc["id"]]
    path = work/(name+".json")
    dump(path, rows)
    result = dict(docs=docs, inputs=manifests, pairs=len(rows), words=sum(d["words"] for d in docs),
                  sentences=sum(d["sentences"] for d in docs),
                  pairs_sha256=sha256(path.read_bytes()).hexdigest())
    dump(folder/(name+".json"),result)
    print(name,len(rows),result["words"])


if __name__ == "__main__":
    merge(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3],sys.argv[4:])
