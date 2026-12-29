"""Measure the overlap with real, blind, one-word editorial changes, not their quality."""
from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
import sys

from research.payload_boundary.collect import load
from research.payload_boundary.negative import HERE
from research.payload_boundary.reader import ALPHAS, layout
from research.payload_boundary.single import dictionary
from wassermark.prose_generate import vocabulary
from wassermark.walsh_clock import WEIGHTS,tail
from wassermark.wordcode import words


def main(source,vocab,ballots,out):
    tok = vocabulary(vocab)
    v = dictionary(tok,"ru")
    rows = [r for r in load(source,ballots) if r.russian and r.bits]
    checks = json.loads((HERE/"single_ru.json").read_bytes())["details"]
    dist,covered,scope = Counter(), Counter(), Counter()
    available = 0
    for i,(r,z) in enumerate(zip(rows,checks,strict=True)):
        if (r.channel,r.question,r.bits)!=(z["group"],z["question"],z["bits"]):
            raise ValueError("archive mismatch")
        if r.natural is None:
            continue
        available += 1
        raw, new = words(r.text), words(r.natural)
        j, = [k for k,(a,b) in enumerate(zip(raw,new,strict=True)) if a!=b]
        x = layout(tok,r.natural)
        ids = [e[1] for p,e in zip(x.head.cumsum(),x.events,strict=True) if p==j]
        dist[len(ids)] += 1
        if len(ids)==1 and ids[0] in v[j==0]:
            scope[str(r.bits)] += 1
            for a in map(str,ALPHAS):
                covered[a] += int(z["passed"][a])
    heights = sorted({len(words(r.text))-1 for r in rows})
    for h in heights:
        prev = 1.
        for s in range(h*int(WEIGHTS[-1])+2):
            current = tail(h,s)
            if not 0.<=current<=prev:
                raise ArithmeticError("non-monotone discrete tail")
            prev = current
    obs = dict(n=len(rows),available=available,lengths=dist,within_dictionary=scope,
               verified_monotone=heights,
               actually_certified=covered)
    out.write_text(json.dumps(obs,indent=2)+"\n")
    print(obs)


if __name__=="__main__":
    main(*map(Path,sys.argv[1:5]))
