"""S38-C4. Literal finite universal quantifier over lexical substitutions."""
from __future__ import annotations

import json
from pathlib import Path
import sys
import time

from research.payload_boundary.boundary import BoundaryPayload
from research.payload_boundary.collect import load
from research.payload_boundary.negative import HERE
from research.payload_boundary.reader import ALPHAS, layout, secret
from wassermark.prose_generate import vocabulary
from wassermark.prose_payload import select
from wassermark.wordcode import words


def lexicon(tok,rows):
    picks = {}
    for i,r in enumerate(rows):
        before, after = words(r.text), words(r.natural)
        j, = [k for k,(a,b) in enumerate(zip(before,after,strict=True)) if a!=b]
        actual = layout(tok,r.natural)
        n = int((actual.head.cumsum()==j).sum())
        if n>=2:
            picks[i] = after[j]
    return sorted(set(picks.values())),picks


def case_count(raw,lex):
    return len(raw)*len(lex) - sum(w in lex for w in raw)


def inspect(tok,r,lex,index,prior):
    reader = BoundaryPayload(tok,secret(r.key))
    raw = words(r.text)
    result = dict(index=index,group=r.channel,question=r.question,bits=r.bits,
                  strict=r.strict,c2=prior["passed"],size=case_count(raw,lex),
                  tested=0,passed={},fail={})
    def test(body,reason):
        panel = reader.candidates(body)
        for level in ALPHAS:
            s = str(level)
            z = select(panel,alpha=level)
            if not z.detected or z.bits!=r.bits or z.value!=r.value:
                why = ("refused" if not z.detected else
                       "width" if z.bits!=r.bits else "number")
                result["fail"].setdefault(s,dict(reason,why=why))
    test(r.text,dict(original=True))
    for k,old in enumerate(raw):
        if len(result["fail"])==len(ALPHAS):
            break
        for w in lex:
            if old==w:
                continue
            body = " ".join(raw[:k]+[w]+raw[k+1:])
            test(body,dict(original=False,position=k,word=w))
            result["tested"] += 1
            if len(result["fail"])==len(ALPHAS):
                break
    for level in map(str,ALPHAS):
        result["passed"][level] = level not in result["fail"]
        if result["passed"][level] and result["tested"]!=result["size"]:
            raise ValueError("uncovered substitutions")
    return result


def summarize(lex,picks,details):
    summary = dict(changes=len(picks),types=len(lex),n=len(details),
                   tested=sum(d["tested"] for d in details))
    for a in map(str,ALPHAS):
        good = [d for d in details if d["passed"][a]]
        summary[a] = dict(origin=sum(not d["fail"].get(a,{}).get("original") for d in details),
                          correct=len(good),strict=sum(d["strict"] for d in good),
                          bits={str(b):sum(d["bits"]==b for d in good) for b in (8,16)},
                          with_c2=sum(d["c2"][a] for d in good),
                          cases=sum(d["tested"] for d in good))
    return dict(summary=summary,lexicon=lex,details=details)


def run(vocab,data,ballots,out):
    tok = vocabulary(vocab)
    src = [r for r in load(data,ballots) if r.russian and r.bits]
    meta = json.loads((HERE/"single_en.json").read_bytes())["details"]
    base = json.loads((HERE/"certificate.json").read_bytes())["details"]
    lex,picks = lexicon(tok,src)
    if len(src)!=36 or len(picks)!=35:
        raise ValueError("initial substitution cohort changed")
    order = sorted(range(36),key=lambda i:(not meta[i]["passed"]["0.01"],i))
    details = []
    cost = sum(case_count(words(r.text),lex) for r,z in zip(src,base,strict=True)
               if z["origin"]["0.01"])
    print("S38-C4",len(lex),cost,flush=True)
    t = time.process_time()
    for i in order:
        r = src[i]
        p = meta[i]
        if (r.channel,r.question,r.bits)!=(p["group"],p["question"],p["bits"]):
            raise ValueError("archive order mismatch")
        rec = inspect(tok,r,lex,i,p)
        if any((not rec["fail"].get(a,{}).get("original"))!=v
               for a,v in base[i]["origin"].items()):
            raise ValueError("inconsistent decision before changes")
        details.append(rec)
        rows = sorted(details,key=lambda z:z["index"])
        result = summarize(lex,picks,rows)
        out.write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n")
        print(i,rec["tested"],rec["passed"],round(time.process_time()-t,2),flush=True)
    print(result["summary"])


if __name__=="__main__":
    run(*map(Path,sys.argv[1:5]))
