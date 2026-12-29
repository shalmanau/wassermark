"""Audit the fixed C4 tables and optionally replay all reported first failures."""
from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
import sys

from research.payload_boundary.boundary import BoundaryPayload
from research.payload_boundary.collect import load
from research.payload_boundary.lexicon import case_count, lexicon, summarize
from research.payload_boundary.negative import HERE
from research.payload_boundary.reader import layout, secret
from wassermark.prose_generate import vocabulary
from wassermark.prose_payload import select
from wassermark.wordcode import words


def read(name):
    return json.loads((HERE/(name+".json")).read_bytes())


def check(test, why):
    if not test:
        raise ValueError(why)


def tables():
    archive = read("lexicon")
    rows, lex = archive["details"], archive["lexicon"]
    origins = read("certificate")["details"]
    c2 = read("single_en")["details"]
    check(len(rows)==36 and lex==sorted(set(lex)) and len(lex)==31,"cohort")
    for i,(row,origin,short) in enumerate(zip(rows,origins,c2,strict=True)):
        check(row["index"]==i and row["c2"]==short["passed"] and
              all(row[f]==short[f] for f in ("group","question","bits","strict")),"C2")
        check(0<=row["tested"]<=row["size"],"case count")
        for a in ("0.01","0.001"):
            passed = row["passed"][a]
            fail = row["fail"].get(a)
            check(passed==(fail is None),"missing counterexample")
            check(origin["origin"][a]==(passed or not fail["original"]),"origin")
            if passed:
                check(row["tested"]==row["size"],"incomplete enumeration")
            elif not fail["original"]:
                check(fail["word"] in lex and fail["position"]>=0,"vocabulary")
        check(not row["passed"]["0.001"] or row["passed"]["0.01"],"nesting")
    check(summarize(lex,range(35),rows)["summary"]==archive["summary"],"summary")
    return archive


def plus_deletion(archive):
    """Descriptive intersection with existing deletion outcomes. One edit per trial."""
    deletions = read("edits")
    summary = {}
    for a in ("0.01","0.001"):
        count = Counter()
        for row,d in zip(archive["details"],deletions,strict=True):
            check(all(row[k]==d[k] for k in ("group","question","bits","strict")),"deletion order")
            if row["passed"][a] and row["c2"][a]:
                r = d["result"]["H"][a]
                check(r["initial"]=="+" and len(r["delete"])==d["n"],"missing deletion")
                if set(r["delete"])=={"+"}:
                    count.update(dict(answers=1,strict=int(row["strict"]),
                                      deletions=d["n"],lexical_cases=row["tested"]))
        summary[a] = dict(count)
    return summary


def replay(tok, data, ballots, archive):
    src = [r for r in load(data,ballots) if r.russian and r.bits]
    lex,picks = lexicon(tok,src)
    check(lex==archive["lexicon"] and len(picks)==35,"input vocabulary")
    out = []
    for r,d in zip(src,archive["details"],strict=True):
        i = d["index"]
        reader = BoundaryPayload(tok,secret(r.key))
        raw = words(r.text)
        check(case_count(raw,lex)==d["size"],"target count")
        trials = [(a,f) for a,f in d["fail"].items() if not f["original"]]
        if i==13:
            trials.append(("0.01",read("witness")["details"][13]["result"]["0.01"]))
        for a,f in trials:
            k,w = f["position"],f["word"]
            check(raw[k]!=w,"identity")
            text = " ".join(raw[:k]+[w]+raw[k+1:])
            x,y = layout(tok,r.text),layout(tok,text)
            n = int((y.head.cumsum()==k).sum())
            # Verify boundary-address changes starting two words after the edit.
            changes = Counter(t for _,t in y.events)
            changes.subtract(t for _,t in x.events)
            def heads(v):
                return [e for flag,e in zip(v.head,v.events,strict=True) if flag]
            u,v = heads(x),heads(y)
            later = 0
            for ((p,c),b),((q,h),t) in zip(u[k+1:],v[k+1:],strict=True):
                check(p==q and b==t and h-c==changes[p],"occurrence displacement")
                later += h!=c
            clean,edited = (reader.detect(s,alpha=float(a)) for s in (r.text,text))
            check(clean.detected and clean.bits==r.bits and clean.value==r.value,"clean")
            why = ("refused" if not edited.detected else "width" if edited.bits!=r.bits
                   else "number" if edited.value!=r.value else "correct")
            check(why==f.get("why",f.get("reason")),"incorrect failure")
            out.append(dict(index=i,level=a,scope="C2" if n==1 else "C4",position=k,
                            parts=n,shifted=later,before=clean.p,after=edited.p,why=why))
    return out


if __name__=="__main__":
    archive = tables()
    print(archive["summary"])
    print("C2, C4 and any deletion",plus_deletion(archive))
    if len(sys.argv)>1:
        vocab,data,ballots,dest = map(Path,sys.argv[1:])
        cases = replay(vocabulary(vocab),data,ballots,archive)
        print(len(cases), "witnesses")
        dest.write_text(json.dumps(cases,indent=2)+"\n")
