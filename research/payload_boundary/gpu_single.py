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


def run(vocab,dest,limit=None,*,index=None):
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
        if index is not None and i != index:
            continue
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
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("vocab", type=Path)
    parser.add_argument("dest", type=Path)
    parser.add_argument("limit", nargs="?", type=int)
    parser.add_argument("--index", type=int, help="One original row of the complete annotated batch")
    args = parser.parse_args()
    if args.index is not None:
        if args.limit is not None:
            parser.error("Use --index by itself or a positional limit")
        if not 0 <= args.index < len(rows()):
            parser.error("Index outside the evaluated payloads")
    run(args.vocab, args.dest, args.limit, index=args.index)
