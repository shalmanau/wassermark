"""Enumerate the two finite edit sets from S38-A. Report every edited position."""
from __future__ import annotations

import argparse
from collections import Counter
import gzip
import json
from pathlib import Path
import statistics
import time

from research.payload_boundary.boundary import BoundaryPayload
from research.payload_boundary.collect import load
from research.payload_boundary.evaluate import attempts
from research.payload_boundary.negative import HERE
from research.payload_boundary.reader import ALPHAS, secret
from wassermark.prose_generate import vocabulary
from wassermark.prose_payload import ProsePayload, select
from wassermark.wordcode import words


def mark(source,candidates,a):
    hit = select(candidates,alpha=a)
    if not hit.detected:
        return "."
    if hit.bits!=source.bits:
        return "w"
    return "+" if hit.value==source.value else "x"


def changes(terms):
    for i, t in enumerate(terms):
        alt = "действительно" if t!="действительно" else "конечно"
        yield "delete", " ".join(terms[:i]+terms[i+1:])
        yield "replace", " ".join(terms[:i]+[alt]+terms[i+1:])


def process(src, profile, ref):
    terms = words(src.text)
    result = {}
    for method,reader in profile.items():
        initial = reader.candidates(src.text)
        if initial!=attempts(ref,"clean",method):
            raise ValueError("S38 version mismatch")
        result[method] = {str(a):dict(initial=mark(src,initial,a),delete="",replace="")
                          for a in ALPHAS}
    for mode,body in changes(terms):
        for method,reader in profile.items():
            decisions = reader.candidates(body)
            for a in ALPHAS:
                result[method][str(a)][mode] += mark(src,decisions,a)
    return dict(group=src.channel,question=src.question,bits=src.bits,strict=src.strict,
                n=len(terms),result=result)


def compute(tok,root,ballots):
    ref = json.loads(gzip.decompress((HERE/"decisions.json.gz").read_bytes()))
    def make(k):
        return {"A":ProsePayload(tok,secret(k)), "H":BoundaryPayload(tok,secret(k))}
    out,profiles = [],{}
    tic = time.perf_counter()
    for i,(r,proof) in enumerate(zip(load(root,ballots),ref,strict=True)):
        if not (r.russian and r.bits):
            continue
        if r.key not in profiles:
            profiles[r.key] = make(r.key)
        out.append(process(r,profiles[r.key],proof))
        print(len(out),round(time.perf_counter()-tic,2),flush=True)
    return out


def describe(rows,method,a):
    view = [r["result"][method][str(a)] for r in rows]
    if any(len(z[m])!=r["n"] for r,z in zip(rows,view,strict=True) for m in ("delete","replace")):
        raise ValueError("missing position")
    summary = dict(n=len(rows),start=sum(z["initial"]=="+" for z in view))
    for mode in ("delete","replace"):
        whole = "".join(z[mode] for z in view)
        c = Counter(whole)
        good = [z[mode] for z in view if z["initial"]=="+"]
        summary[mode] = dict(positions=c.total(),correct=c["+"],other_number=c["x"],
            other_width=c["w"],refused=c["."],
            mean_rate=statistics.mean(z[mode].count("+")/len(z[mode]) for z in view),
            all_edits=sum(set(z[mode])=={"+"} for z in view),
            original_and_all=sum(set(t)=={"+"} for t in good),
            kept=sum(t.count("+") for t in good),possible=sum(map(len,good)),
            strict_all=sum(r["strict"] and z["initial"]=="+" and set(z[mode])=={"+"}
                           for r,z in zip(rows,view,strict=True)))
    success = [set(z["initial"]+z["delete"]+z["replace"])=={"+"} for z in view]
    summary["both"] = sum(success)
    summary["strict_both"] = sum(v and r["strict"] for r,v in zip(rows,success,strict=True))
    summary["any_error"] = sum(bool(set(z["initial"]+z["delete"]+z["replace"])&{"x","w"}) for z in view)
    return summary


def report(rows):
    if len(rows)!=36 or [sum(r["bits"]==b for r in rows) for b in (8,16)]!=[18,18]:
        raise ValueError("expected 36 marked responses")
    z = {str(b):{str(a):{m:describe([r for r in rows if b=="all" or r["bits"]==b],m,a)
                        for m in "AH"} for a in ALPHAS} for b in ("all",8,16)}
    g = z["8"]["0.01"]["H"]
    z["gate"] = g["both"]>=6 and not g["any_error"]
    return z


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("ledger",type=Path)
    p.add_argument("result",type=Path)
    p.add_argument("--collect",nargs=3,type=Path,metavar=("VOCAB","RESULTS","BALLOTS"))
    opt = p.parse_args()
    if opt.collect:
        records = compute(vocabulary(opt.collect[0]),opt.collect[1],opt.collect[2])
        opt.ledger.write_text(json.dumps(records,indent=2)+"\n")
    stats = report(json.loads(opt.ledger.read_bytes()))
    opt.result.write_text(json.dumps(stats,indent=2)+"\n")
    print("S38-A finished",stats["gate"])
