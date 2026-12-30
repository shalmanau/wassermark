"""S79-H follow-up against the frozen S79 tables plus an explicit byte."""

from functools import lru_cache
import json
from pathlib import Path
from random import Random
from statistics import mean

from .bench import SEEDS,strict_coverage
from .codec import MODES, SearchLimit, words
from .hybrid import ByteBook, ByteStrict, Hybrid


def check(b,value,answer):
    seq=words(answer.text)
    assert b.read("\n".join(seq).upper())==value
    b._score=lru_cache(4096)(b._score)
    b._jump=lru_cache(4096)(b._jump)
    counts=[0,0,0]
    sensitive=0
    for i,w in enumerate(seq):
        other=next(x for x in seq[i+1:]+seq[:i] if x!=w)
        got=b.decode(seq[:i]+[other]+seq[i+1:])
        counts[0 if got==value else 2 if got is None else 1]+=1
        danger=(b.sensitive(i) if isinstance(b,Hybrid) else
                False if isinstance(b,ByteStrict) else i in answer.positions)
        sensitive+=int(danger)
        if not danger:
            assert got==value
    if isinstance(b,Hybrid):
        assert sensitive<=len(seq)//5
    del b._score,b._jump
    return dict(words=len(seq),edits=answer.edits,active=sensitive,replace=counts)


def once(arm,i,rows,budget,seed,mode,weights,value):
    if mode.startswith("H"):
        b=Hybrid(seed,r=int(mode[1:]),weights=weights)
    elif mode=="strict":
        b=ByteStrict(seed)
    else:
        b=ByteBook(seed,mode=mode)
    row=dict(arm=arm,id=i,seed=seed,mode=mode,weights=weights,p=b.p,value=value)
    try:
        job=b.analyze(rows,value,budget)
        mass=strict_coverage(b,rows,budget) if mode=="strict" else job.fractions
    except SearchLimit as exc:
        return dict(**row,limit=str(exc),mass={1:0,8:0,64:0})
    if job.result is not None:
        row["hit"]=check(b,value,job.result)
    return dict(**row,mass={str(w):n for w,n in mass.items()},work=job.transitions)


def aggregate(sub):
    a=[x["hit"] for x in sub if "hit" in x]
    counts=[sum(x["replace"][k] for x in a) for k in range(3)]
    return dict(hits=len(a),edits=round(mean(x["edits"] for x in a),2) if a else None,
                words=sum(counts),replace=counts)


def summarize(data):
    for arm in ("C","P"):
        for weights in ("equal","short","byte"):
            w="8" if weights=="short" else "1"
            cells=[x for x in data if x["arm"]==arm and x["weights"]==weights]
            for mode in MODES+("strict","H3","H7"):
                sub=[x for x in cells if x["mode"]==mode]
                assert len(sub)==72
                group=aggregate(sub)
                score={v:round(mean(x["mass"][v]/x["p"] for x in sub),8)
                       for v in ("1","8","64") if v in sub[0]["mass"]}
                docs=[round(mean(x["mass"][w]/x["p"] for x in sub if x["id"]==i),8)
                      for i in sorted(set(x["id"] for x in sub))]
                yield dict(arm=arm,mode=mode,weights=weights,coverage=score,by_doc=docs,
                           limits=sum("limit" in x for x in sub),**group)


def pairwise(data):
    for weights in ("equal","short","byte"):
        all_hits={(x["id"],x["seed"],x["mode"]):x for x in data
                  if x["arm"]=="C" and "hit" in x and x["weights"]==weights}
        for mode in ("grid","adaptive","dense","strict","H3"):
            common=[(i,s) for i,s,m in all_hits if m=="H7" and (i,s,mode) in all_hits]
            yield dict(weights=weights,mode=mode,
                       **{m:aggregate([all_hits[i,s,m] for i,s in common]) for m in (mode,"H7")})


def main():
    from research.inline_s75.run import records
    base=Path(__file__).with_name("results.json")
    original=json.loads(base.read_text())["data"]
    rng=Random(79031)
    data=[]
    for arm,i,text,rows,formal,_ in records():
        budget=len(words(text))//4
        for seed in SEEDS:
            target=rng.randrange(256)
            for weights in ("equal","short","byte"):
                modes=("H3","H7") if weights!="byte" else MODES+("strict","H3","H7")
                for mode in modes:
                    value=target if weights=="byte" else "h"
                    data.append(once(arm,i,rows,budget,seed,mode,weights,value))
        print(arm,i,len(data),flush=True)
    stats=list(summarize(original+data))
    paired=list(pairwise(original+data))
    result=base.with_name("hybrid_results.json")
    result.write_text(json.dumps(dict(summary=stats,pairwise=paired,data=data),
                                 separators=(",",":"))+"\n")
    for x in stats:
        if x["mode"].startswith("H") or x["weights"]=="byte":
            print(x["arm"],x["weights"],x["mode"],x["coverage"],x["hits"],x["replace"],x["limits"])


if __name__=="__main__":
    main()
