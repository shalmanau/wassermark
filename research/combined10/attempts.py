"""One-word robustness and negative role profiles, independent of any writer's key."""
from collections import Counter
import itertools
import json
from pathlib import Path
import sys
import time
import numpy as np
from scipy.stats import binomtest

from wassermark.exercise_reader import ExerciseKey,ExerciseReader,NestedScores
from wassermark import grammar_verb as gv

KEYS=(634901,634907,634909)
LEVELS=(.001,.01)
HERE=Path(__file__).parent


def variant_words(row):
    seen=gv.extract(row)
    assert list(map(len,seen))==[1]*7
    others=[]
    for j in range(7):
        a=int(0 in seen[j])
        others.append(gv.ge._load()[0][j][a]["en"] if j<6 else gv.ACTIONS[a][0])
    others.append("absquatulation")
    assert sum(map(len,gv.extract(" ".join(others))))==7
    return others


def variants(text):
    w=gv.ge._WORD.findall(gv.normalized(text))
    n=len(w)
    yield "original",text
    yield "typed"," ".join(w)
    for j in range(n):
        yield "delete"," ".join(w[:j]+w[j+1:])
    for j,k in itertools.combinations(range(n),2):
        yield "pair"," ".join(w[:j]+w[j+1:k]+w[k+1:])
    for x in variant_words(text):
        for j in range(n+1):
            yield "insert"," ".join(w[:j]+[x]+w[j:])
            if j<n:
                yield "sub"," ".join(w[:j]+[x]+w[j+1:])


def positive(out,*,factory=ExerciseReader):
    records=[]
    summary=Counter()
    for seed in KEYS:
        reader=factory(None,ExerciseKey.demo(seed))
        for j in range(30):
            for lang in ("en","ru"):
                rng=np.random.default_rng([634911,seed,j])
                bits=8*(j%3)
                value=int.from_bytes(rng.bytes(j%3),"big") if bits else None
                text=reader.grammar.write(bits,value,lang=lang,rng=rng)
                d=dict(seed=seed,j=j,lang=lang,bits=bits,value=value,text=text)
                records.append(d)
                summary["attempts"]+=1
                if text is None:
                    summary["unavailable"]+=1
                    continue
                summary["issued"]+=1
                for a,t in variants(text):
                    s=reader.evaluate(t)
                    assert isinstance(s,NestedScores)
                    for level in LEVELS:
                        h=s.decide(level)
                        if not h.detected or (h.bits,h.value)!=(bits,value):
                            raise AssertionError((seed,j,lang,level,text,t,a,h))
                    summary[a]+=1
        print(seed,summary,flush=True)
    out.write_text(json.dumps(dict(summary=dict(summary),cases=records),indent=2,ensure_ascii=False)+"\n")


def sample():
    rng=np.random.default_rng(634921)
    for i in range(20000):
        row=rng.integers(gv.CAPACITY)
        levels=rng.permutation(6)
        for k in range(3):
            terms=["after"]+[v["en"] for j,v in enumerate(gv.ge.concepts(row[:6])) if j not in levels[:k]]
            terms.append(gv.ACTIONS[row[-1]][0])
            yield i,k," ".join(terms)


def negative(out,*,factory=ExerciseReader):
    by_key=[]
    for seed in KEYS:
        reader=factory(None,ExerciseKey.demo(seed))
        reader.evaluate(next(sample())[2])
        hits=np.zeros((3,2),dtype=np.int64)
        ms=[]
        for i,k,text in sample():
            t=time.process_time_ns()
            s=reader.evaluate(text)
            lo,hi=(s.decide(a) for a in LEVELS)
            ms.append((time.process_time_ns()-t)/1e6)
            assert isinstance(s,NestedScores)
            if lo.detected:
                assert hi==lo
            hits[k,0]+=lo.detected
            hits[k,1]+=hi.detected
        strata=[]
        for k in range(3):
            for j,a in enumerate(LEVELS):
                n,b=i+1,int(hits[k,j])
                p=binomtest(b,n,a,alternative='greater').pvalue
                strata.append(dict(roles=7-k,level=a,n=n,hits=b,ci=list(binomtest(b,n).proportion_ci()),
                                   adjusted=min(1.,18*p)))
        by_key.append(dict(seed=seed,ms=np.percentile(ms,[50,95,99]).tolist(),strata=strata))
        out.write_text(json.dumps(by_key,indent=2)+"\n")
        print(seed,hits.tolist(),by_key[-1]["ms"],flush=True)


if __name__=="__main__":
    {"positive":positive,"negative":negative}[sys.argv[1]](Path(sys.argv[2]))
