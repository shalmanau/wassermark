"""Cross-check S38-G by calling each standalone detector on the saved texts."""
from __future__ import annotations

import gzip
import json
from pathlib import Path
import sys

from research.payload_boundary.boundary import BoundaryPayload
from research.payload_boundary.reader import secret
from wassermark.prose_generate import vocabulary
from wassermark.prose_payload import ProsePayload, select
from wassermark.wordcode import words


def signed_tail(blocks):
    """Exact null on independent sign flips via integer polynomial counts."""
    hist = {0: 1}
    for b in blocks:
        new = {}
        for total, count in hist.items():
            for value in (total+b, total-b):
                new[value] = new.get(value, 0) + count
        hist = new
    target = sum(blocks)
    return sum(c for t,c in hist.items() if t >= target) / (1 << len(blocks))


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def check(vocab, path):
    tok = vocabulary(vocab)
    src = json.loads((path/"gpu_answers.json").read_bytes())["answers"]
    led = json.loads(gzip.decompress((path/"gpu_decisions.json.gz").read_bytes()))
    report = json.loads((path/"gpu_results.json").read_bytes())
    totals = [0,0]
    differences = [0]*12
    checked = 0
    observed = set()
    for row,r in zip(src,led,strict=True):
        i = row["source"]
        observed.add((i,row["arm"]))
        require(row["key"]==r["info"]["seed"]==380501+i and r["info"]["question"]==i,
                "question or seed")
        require(r["info"]["strict"]==(row["grade"]=="1111"),"strict quality")
        if row["natural"] is not None:
            a,b = words(row["text"]),words(row["natural"])
            require(sum(x!=y for x,y in zip(a,b,strict=True))==1,"one-word edit")
        key = secret(row["key"])
        for j,reader in enumerate((ProsePayload(tok,key), BoundaryPayload(tok,key))):
            joint = row["natural"] is not None
            for v,s in (("clean",row["text"]),("natural",row["natural"])):
                if s is None:
                    require(v not in r["obs"],"unexpected missing observation")
                    continue
                actual = reader.candidates(s)
                marker = r["obs"][v][0]
                pairs = [marker,*r["obs"][v][j+1]]
                for b,saved in zip((0,8,16),pairs,strict=True):
                    x = actual[b]
                    require([x.guess,x.p,x.tied,x.units]==saved,"detector discrepancy")
                checked += 1
                out = select(actual,alpha=.01)
                joint &= (out.detected and row["arm"]=="local"+str(out.bits)
                          and row["payload"]==out.value)
            if joint:
                totals[j] += 1
                differences[i] += 2*j-1
    expected = {(i,a) for i in range(12) for a in ("plain","local","local8","local16")}
    require(observed==expected and len(src)==48,"incomplete comparison")
    p = signed_tail(differences)
    require(totals==[report["joint"]["0.01"][m]["both"] for m in "AH"],"joint counts")
    require(differences==report["primary"]["blocks"] and p==report["primary"]["p"],
            "paired sign test")
    return dict(checks=checked,exact=totals,blocks=differences,p=p)


if __name__=="__main__":
    print(check(*map(Path,sys.argv[1:3])))
