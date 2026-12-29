"""Development only. All fictional sources were seen before this experiment."""
from __future__ import annotations

from collections import Counter
import json
from time import process_time

import numpy as np

from wassermark.wordcode import words
from .projection import MODES, POLICIES, HERE, HU, shift, screen, grids, save
from .grid import choose, compose, table, vectors


def edits(seq,other):
    for i in range(len(seq)+1):
        yield "insert",seq[:i]+[other]+seq[i:]
        if i<len(seq):
            yield "delete",seq[:i]+seq[i+1:]
            yield "replace",seq[:i]+[other]+seq[i+1:]


def check(rows,budget,policy,k,seed,example):
    path=choose(rows,budget,k)
    text=compose(rows,path)
    seq=words(text)
    z=shift(seed)
    assert policy.reading(text,z)==policy.reading(" \n".join(seq).upper(),z)==HU
    before,guaranteed=policy.project(seq)
    assert list(guaranteed)==[int(example[kind]) for kind in ("delete","replace","insert")]
    hidden=next(w for w in ("посторонний","заменитель","включение","заметка","проверяемый",
                             "происшествие","назначение","рассматривать","примеры")
                if w not in seq and (not policy.limit or not policy.keep(w)))
    vis=next(w for w in ("р", "ы", "яя", "м", "рд", "юэ","фы","дц","гг","ее")
             if w not in seq and policy.keep(w))
    passed={}
    for role,term in (("other",hidden),("anchor",vis)):
        tally={kind:Counter() for kind in ("insert","delete","replace")}
        for kind,s in edits(seq,term):
            result=policy.reading(" ".join(s),z)
            stat=tally[kind]
            stat["n"]+=1
            if policy.project(s)[0]==before:
                stat["same"]+=1
                assert result==HU
            stat["ok" if result==HU else "wrong" if result is not None else "miss"]+=1
        passed[role]=tally
        if role=="other":
            for kind in tally:
                assert tally[kind]["same"]==int(example[kind])
    return dict(path=path,n=len(seq),cost=int(example["cost"]),tests=passed)


def run():
    report=screen()
    corpus=list(grids())
    start=process_time()
    for name,p in POLICIES.items():
        dest=HERE/(name+".json")
        if not report[name]["eligible"]:
            continue
        data=[]
        for i,rows,budget in corpus:
            raw=vectors(rows,budget,p)
            curves={m:table(raw,m) for m in MODES}
            trials=curves["letters"]["trials"]
            cases={key:check(rows,budget,p,v,int(key),raw[v]) for key,v in trials.items() if v is not None}
            assert all(table_["possible"]<=report[name]["maximum"][i-1] for table_ in curves.values())
            data.append(dict(id=i,paths=len(raw),profiles=curves,readings=cases))
            print(name,i,len(raw),round(curves["letters"]["joint"],5),len(cases),round(process_time()-start,1),flush=True)
            del raw
        save(dest,data)


def summary():
    eligible=json.loads((HERE/"upper.json").read_bytes())
    summary={}
    for name,b in eligible.items():
        if not b["eligible"]:
            continue
        rows=json.loads((HERE/(name+".json")).read_bytes())
        assert len(rows)==6
        results={}
        for profile in MODES:
            panel=[r["profiles"][profile] for r in rows]
            stats={k:float(np.mean([v[k] for v in panel])) for k in ("coverage","joint","upper_joint")}
            for k in ("delete","insert","replace","cost","given_release"):
                stats[k]=float(np.average([v[k] for v in panel],weights=[v["coverage"] for v in panel]))
            results[profile]=stats
        mechanical={}
        for role in ("other","anchor"):
            mechanical[role]={}
            for kind in ("delete","replace","insert"):
                tally=Counter()
                for r in rows:
                    for case in r["readings"].values():
                        tally.update(case["tests"][role][kind])
                mechanical[role][kind]=dict(tally)
        summary[name]=dict(measures=results,mechanical=mechanical,issued=sum(len(r["readings"]) for r in rows))
    for name,b in summary.items():
        row=b["measures"]["letters"]
        b["meets"]=row["coverage"]>=.60 and row["joint"]>=.30 and \
            row["joint"]>=summary["B"]["measures"]["letters"]["joint"]+.05
        print(name,b["issued"],b["meets"],*(round(row[k],4) for k in ("coverage","joint","upper_joint","cost")))
    save(HERE/"summary.json",summary)
    return summary


if __name__=="__main__":
    run()
    summary()
