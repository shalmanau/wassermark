"""Look for explicit one-ID failures. No guarantee inferred from unsuccessful search."""
from __future__ import annotations

import json
from pathlib import Path
import sys

from research.payload_boundary.boundary import BoundaryPayload
from research.payload_boundary.gpu_audit import rows
from research.payload_boundary.negative import HERE
from research.payload_boundary.reader import ALPHAS, secret
from wassermark.prose_generate import vocabulary
from wassermark.prose_payload import select
from wassermark.wordcode import words


def screen(tok,r,info):
    h = BoundaryPayload(tok,secret(r.key))
    raw = words(r.text)
    status = {a:dict(reason="original") for a,v in info["initial"].items() if v!="+"}
    order = sorted(range(len(raw)),key=lambda k:(info["deletions"]["0.01"][k]=="+",
                       info["deletions"]["0.001"][k]=="+"))
    for w in ("действительно","дом","в"):
        for k in order:
            if len(status)==2:
                break
            if raw[k]==w or len(tok.encode(("" if k==0 else " ")+w,add_special_tokens=False).ids)!=1:
                continue
            trial = " ".join(raw[:k]+[w]+raw[k+1:])
            choices = h.candidates(trial)
            for a in ALPHAS:
                if str(a) in status:
                    continue
                z = select(choices,alpha=a)
                if z.bits!=r.bits or z.value!=r.value or not z.detected:
                    status[str(a)] = dict(reason="incorrect" if z.detected else "refused",
                                          position=k,word=w)
    for a in ALPHAS:
        status.setdefault(str(a),dict(reason="inconclusive"))
    return dict(status=status)


def run(vocab,checkpoint,dest):
    tok = vocabulary(vocab)
    ledger = json.loads((HERE/"gpu_audit.json").read_bytes())
    proof = json.loads(checkpoint.read_bytes())
    for i,r in enumerate(rows()):
        if ledger[i]["initial"]["0.01"]=="+" and str(i) not in proof:
            proof[str(i)] = screen(tok,r,ledger[i])
    dest.write_text(json.dumps(proof,indent=2,ensure_ascii=False)+"\n")


if __name__=="__main__":
    run(*map(Path,sys.argv[1:4]))
