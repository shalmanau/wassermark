"""Reapply the complete C2 procedure on an already reviewed cohort."""
from __future__ import annotations

import json
from pathlib import Path
import sys
import time

from research.payload_boundary import certificate, single, witness
from research.payload_boundary.boundary import BoundaryPayload
from research.payload_boundary.gpu_audit import rows
from research.payload_boundary.negative import HERE
from research.payload_boundary.reader import ALPHAS, layout, secret
from wassermark.prose_generate import vocabulary


def run(vocab,dest,limit=None):
    tok = vocabulary(vocab)
    v = single.dictionary(tok,"ru")
    w = single.dictionary(tok,"en")
    for first in v:
        v[first].update(w[first])
    src = rows()
    ledger = json.loads((HERE/"gpu_audit.json").read_bytes())
    results = {}
    t = time.process_time()
    for i in sorted(range(len(src)),key=lambda i:(-src[i].bits,i)):
        if limit is not None and len(results)>=limit:
            break
        r = src[i]
        if ledger[i]["initial"]["0.01"]!="+":
            continue
        reader = BoundaryPayload(tok,secret(r.key))
        initial = layout(tok,r.text)
        proof = certificate.inspect(r,reader)
        allowed = {a:passed and proof["single"]["kept"][a]["other"]==initial.wc
                   for a,passed in proof["origin"].items()}
        test = single.stage(reader,r,v,i,initial,allowed)
        status = witness.inspect(r,reader,v,proof,test)
        results[i]=dict(proof=proof,check=test,status=status)
        dest.write_text(json.dumps(results,indent=2,ensure_ascii=False)+"\n")
        print(i,allowed,status,round(time.process_time()-t,2),flush=True)


if __name__=="__main__":
    run(*map(Path,sys.argv[1:3]),limit=int(sys.argv[3]) if len(sys.argv)>3 else None)
