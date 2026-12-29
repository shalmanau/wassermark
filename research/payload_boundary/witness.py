"""Empirical completeness check for S38-C2. Only direct reader outputs count."""
from __future__ import annotations

import json
from pathlib import Path
import sys
import time

from research.payload_boundary.boundary import BoundaryPayload
from research.payload_boundary.certificate import fresh, materials
from research.payload_boundary.collect import load
from research.payload_boundary.negative import HERE
from research.payload_boundary.reader import ALPHAS, layout, secret
from research.payload_boundary.single import dictionary, success
from wassermark.prose_generate import vocabulary
from wassermark.prose_payload import select
from wassermark.wordcode import words


def weakest(reader,source):
    tok = reader.local.tok
    raw = words(source.text)
    seed = layout(tok,source.text)
    value = {first:fresh(tok,seed,first) for first in (True,False)}
    def lower(k):
        x = layout(tok," ".join(raw[:k]+[value[k==0]]+raw[k+1:]))
        pos = x.head.cumsum()
        fixed = [e for flag,e in zip(x.head & (pos!=k) & (pos!=k+1),x.events,strict=True) if flag]
        return int(materials(reader,fixed,source.bits)[source.value])
    return min(range(len(raw)), key=lower)


def inspect(source,reader,vocab,origin,single):
    raw = words(source.text)
    tok = reader.local.tok
    original = reader.candidates(source.text)
    status = {}
    for alpha in ALPHAS:
        good = success(original,source,alpha)
        if good!=origin["origin"][str(alpha)]:
            raise ValueError("unexpected clean result")
        if not good:
            status[str(alpha)] = dict(reason="original")
        elif single["passed"][str(alpha)]:
            status[str(alpha)] = dict(reason="certified")
    if len(status)==len(ALPHAS):
        return status
    def trial(k,w):
        if raw[k]==w:
            return
        text = " ".join(raw[:k]+[w]+raw[k+1:])
        x = layout(tok,text)
        if x.wc!=len(raw) or int((x.head.cumsum()==k).sum())!=1:
            raise ArithmeticError("not a single-ID substitution")
        panel = reader.candidates(text)
        for a in ALPHAS:
            if success(panel,source,a):
                continue
            if str(a) in status:
                if status[str(a)]["reason"]=="certified":
                    raise ArithmeticError("certificate contradiction")
                continue
            z = select(panel,alpha=a)
            reason = "incorrect" if z.detected else "refused"
            status[str(a)] = dict(reason=reason,position=k,word=w)
    for k in range(len(raw)):
        w = "действительно" if raw[k]!="действительно" else "конечно"
        if w in vocab[k==0].values():
            trial(k,w)
        if len(status)==len(ALPHAS):
            return status
    preferred = []
    if single["cases"]:
        preferred.append((single["cases"]-len(vocab[True]))//len(vocab[False]))
    preferred.append(weakest(reader,source))
    for k in dict.fromkeys(preferred):
        suffix = set(reader.local.ids(" ".join(raw[k:])))
        eligible = vocab[k==0]
        for t in sorted(eligible,key=lambda j:(j not in suffix,j)):
            trial(k,eligible[t])
            if len(status)==len(ALPHAS):
                return status
    for a in ALPHAS:
        status.setdefault(str(a),dict(reason="inconclusive"))
    return status


def run(vocab,root,ballots,out):
    tok = vocabulary(vocab)
    v = dictionary(tok,"ru")
    rows = [r for r in load(root,ballots) if r.russian and r.bits]
    stage1 = json.loads((HERE/"certificate.json").read_bytes())["details"]
    stage2 = json.loads((HERE/"single_ru.json").read_bytes())["details"]
    records = []
    tic = time.perf_counter()
    for i,(r,z,a) in enumerate(zip(rows,stage1,stage2,strict=True)):
        if (r.channel,r.question,r.bits)!=(a["group"],a["question"],a["bits"]):
            raise ValueError("different source")
        res = inspect(r,BoundaryPayload(tok,secret(r.key)),v,z,a)
        records.append(dict(index=i,result=res))
        print(i,[d["reason"] for d in res.values()],round(time.perf_counter()-tic,2),flush=True)
    summary = {}
    for alpha in map(str,ALPHAS):
        total = [r["result"][alpha]["reason"] for r in records]
        summary[alpha] = {k:total.count(k) for k in sorted(set(total))}
    print(summary)
    out.write_text(json.dumps(dict(summary=summary,details=records),indent=2,
                              ensure_ascii=False)+"\n")


if __name__=="__main__":
    run(*map(Path,sys.argv[1:5]))
