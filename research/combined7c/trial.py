"""Fresh unmarked games and paired re-evaluation of existing positive cases."""
import argparse
from collections import Counter,defaultdict
import json
from pathlib import Path
import time
import numpy as np
from scipy.stats import binomtest

from wassermark.joint_reader import JointKey
from wassermark.relation_reader import ThemedReader,RoutedReader
from wassermark.relation_payload import render,edges
from wassermark.relation_picnic import public_search,render_picnic,soft_cost
from wassermark.prose_generate import vocabulary
from research.combined6.positive import result
from research.combined7 import screen
from research.relation_picnic import tasks

KEYS=(632951,632953,632957)
LEVELS=(.001,.01)


def corpus(n,j,theme):
    rng=np.random.default_rng([632947,n,j])
    for _ in range(6000):
        graph=tuple(tuple(map(int,rng.permutation(n))) for _ in range(3 if n==8 else 4))
        text=(render if theme=='concert' else render_picnic)(graph)
        search=public_search(text)
        assert search.complete and search.theme==theme and search.graph==edges(graph)
        assert 0<search.cost<.001 and search.radius is not None
        yield text


def null(tok,out):
    v=vocabulary(tok)
    records=[]
    for n in (8,10):
        for j,theme in enumerate(tasks.THEMES):
            sample=list(corpus(n,j,theme))
            for key in KEYS:
                reader=ThemedReader(v,JointKey.demo(key))
                reader.detect(sample[0])
                counts=Counter()
                times=[]
                for text in sample:
                    t=time.process_time_ns()
                    decision=reader.evaluate(text)
                    a,b=[decision.decide(u) for u in LEVELS]
                    times.append((time.process_time_ns()-t)/1e6)
                    assert a==b and decision.costs.game>0 and decision.prose.p==1
                    counts[a.reason]+=1
                    counts['detected']+=a.detected
                    strict=reader.game.decode(text,alpha=.001)
                    counts['strict']+=strict.detected
                    if strict.detected:
                        assert (a.detected,a.bits,a.value)==(True,strict.bits,strict.value)
                count=counts['detected']
                nc=len(sample)
                adjusted=[min(1.,24*binomtest(count,nc,a,alternative='greater').pvalue)
                          for a in LEVELS]
                ci=list(binomtest(count,nc).proportion_ci())
                ms=np.percentile(times,[50,95,99]).tolist()
                records.append(dict(theme=theme,animals=n,key=key,n=nc,**dict(counts),
                                    ms=ms,adjusted=adjusted,ci=ci))
                out.write_text(json.dumps(records,indent=2)+"\n")
                print(theme,n,key,count,ms,flush=True)


def positive(tok,out):
    v=vocabulary(tok)
    class Pair(RoutedReader):
        def __init__(self,vocab,key):
            super().__init__(vocab,key)
            self.new=ThemedReader(vocab,key)

    def additional():
        for pair,n,kind,data,text in screen.examples(v,Pair):
            yield "old",pair,n,kind,data,text
        texts=screen.readlines(tasks.HERE/'outputs.jsonl')
        readers={k:Pair(v,JointKey.demo(k)) for k in tasks.TEST}
        for c in tasks.cases(False):
            for j,label in enumerate(tasks.PROMPTS):
                text=texts[c['id']*len(tasks.PROMPTS)+j]
                yield c['theme'],readers[c['seed']],c['animals'],label,c['data'],text

    observations=defaultdict(Counter)
    ms=defaultdict(list)
    for i,(theme,prev,n,kind,data,text) in enumerate(additional(),1):
        r=prev.new
        solo=r.game.decode(text,alpha=.001)
        bits,value=(8*len(data),int.from_bytes(data,"big")) if data else (0,None)
        t=time.process_time_ns()
        scores=r.evaluate(text)
        answers={a:scores.decide(a) for a in LEVELS}
        ms[n].append((time.process_time_ns()-t)/1.e6)
        before=prev.evaluate(text)
        for a,g in answers.items():
            c=observations[theme,n,kind,a]
            reference=result(before.decide(a),bits,value)
            strict=result(solo,bits,value)
            now=result(g,bits,value)
            c['n']+=1
            c["strict"]+=strict=="correct"
            c["r7b"]+=reference=="correct"
            c[now]+=1
            c['lost']+=reference=="correct" and now!="correct"
            c['gained']+=reference!="correct" and now=="correct"
            c['new_wrong']+=reference!="wrong" and now=="wrong"
            c['other']+=getattr(scores.costs,'game',0)==0
        if i%500==0:
            print("processed",i,flush=True)
    records=[dict(theme=theme,animals=n,kind=kind,alpha=a,**dict(vals))
             for (theme,n,kind,a),vals in observations.items()]
    times={k:np.percentile(v,[50,95,99]).tolist() for k,v in ms.items()}
    out.write_text(json.dumps(dict(metrics=records,times_ms=times),indent=2)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("tok",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--audit",type=Path)
    p.add_argument("--positive",action="store_true")
    args=p.parse_args()
    if args.audit:
        screen.structural_cost=soft_cost
        screen.RelationReader=ThemedReader
        screen.audit(args.audit,args.tok,args.out)
    elif args.positive:
        positive(args.tok,args.out)
    else:
        null(args.tok,args.out)
