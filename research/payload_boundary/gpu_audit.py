"""Post-disclosure finite deletions in the fresh cohort."""
from __future__ import annotations

import json
from pathlib import Path
import sys

from research.payload_boundary.boundary import BoundaryPayload
from research.payload_boundary.collect import Source
from research.payload_boundary.every import mark
from research.payload_boundary.negative import HERE
from research.payload_boundary.reader import ALPHAS, layout, secret
from wassermark.prose_generate import vocabulary
from wassermark.wordcode import words


def rows():
    return [Source("S38-G",r["source"],str(r["bits"]),r["key"],r["payload"],r["text"],
                   r["natural"],r["grade"]=="1111")
            for r in json.loads((HERE/"gpu_answers.json").read_bytes())["answers"] if r["bits"]]


def main(vocab,dest):
    tok = vocabulary(vocab)
    records = []
    for i,r in enumerate(rows()):
        h = BoundaryPayload(tok,secret(r.key))
        raw,edited = words(r.text),words(r.natural)
        j, = [k for k,(u,v) in enumerate(zip(raw,edited,strict=True)) if u!=v]
        n = int((layout(tok,r.natural).head.cumsum()==j).sum())
        origin = h.candidates(r.text)
        initial = {str(a):mark(r,origin,a) for a in ALPHAS}
        results = {str(a):"" for a in ALPHAS}
        if initial["0.01"]=="+":
            for k in range(len(raw)):
                p = h.candidates(" ".join(raw[:k]+raw[k+1:]))
                for a in ALPHAS:
                    results[str(a)] += mark(r,p,a)
        records.append(dict(index=i,q=r.question,bits=r.bits,strict=r.strict,
                            natural_width=n,n=len(raw),initial=initial,deletions=results))
        dest.write_text(json.dumps(records,indent=2)+"\n")
        print(i,r.bits,initial,n,flush=True)
    if len(records)!=24 or sum(t["initial"]["0.01"]=="+" for t in records)!=8:
        raise ValueError("S38-G mismatch")


if __name__=="__main__":
    main(*map(Path,sys.argv[1:3]))
