"""Public R8 selection on new, unmarked inputs and on one-word transformations."""
from collections import Counter
import json
from pathlib import Path
import sys
import time
import numpy as np
from scipy.stats import binomtest

from wassermark.event_reader import EventCosts,UniversalReader,UniversalKey
from wassermark.event_text import _WORD,normalize
from wassermark import event_extra as lex

KEYS=(633701,633709,633713)
ALPHAS=(.001,.01)


def corpus(s,count):
    rng=np.random.default_rng([633721,s])
    for i in range(count):
        a,b,c=(rng.choice(187,2,replace=False).tolist() for _ in range(3))
        rows=((None if s<6 else a[0],b[0],c[0]),(a[1],b[1],None if s<5 else c[1]))
        text=lex.render(rows,'ru' if i%2 else 'en')
        assert lex.extract(text)==rows
        yield text


def null(out):
    data=[]
    for s,n in [(5,20000),(4,20000),(6,6000)]:
        docs=list(corpus(s,n))
        for key in KEYS:
            reader=UniversalReader(None,UniversalKey.demo(key))
            reader.detect(docs[0])
            prices=[]
            counts=Counter()
            times=[]
            for text in docs:
                tic=time.process_time_ns()
                scores=reader.evaluate(text)
                x,y=[scores.decide(a) for a in ALPHAS]
                times.append((time.process_time_ns()-tic)/1.e6)
                assert isinstance(scores.costs,EventCosts) and x==y and 0<scores.costs.total<=.001
                prices.append(scores.costs.total)
                if x.detected:
                    counts.update(x.channels)
            k=sum(counts.values())
            info=dict(key=key,s=s,n=n,reject_null=k,channels=dict(counts),
                      price_range=[min(prices),max(prices)],ms=np.percentile(times,[50,95,99]).tolist(),
                      ci=list(binomtest(k,n).proportion_ci()),
                      adjusted=min(1.,9*binomtest(k,n,.001,alternative='greater').pvalue))
            data.append(info)
            print(s,key,k,dict(counts),round(info['ms'][1],4),info['adjusted'],flush=True)
            out.write_text(json.dumps(data,indent=2)+"\n")


def edits(text,lang,i):
    alias=lex.aliases()
    hits=[m for m in _WORD.finditer(text) if normalize(m[0]) in alias]
    m=hits[i%len(hits)]
    role,id_=alias[normalize(m[0])]
    other=lex.vocabulary()[role][(id_+17)%187]['en' if lang=='en' else 'form']
    yield "full",text
    yield "sub",text[:m.start()]+other+text[m.end():]
    yield "del",text[:m.start()]+text[m.end():]
    yield "ins",("Liam " if lang=="en" else "Лиам ")+text


def positive(out):
    groups=[]
    for seed in KEYS:
        reader=UniversalReader(None,UniversalKey.demo(seed))
        for w in range(9):
            counts=Counter()
            times=[]
            rng=np.random.default_rng([633733,seed,w])
            for i in range(20):
                data=rng.bytes(w) if w else None
                for lang in ('ru','en'):
                    txt=reader.events.write(data,lang=lang)
                    for tag,text in edits(txt,lang,i):
                        tic=time.process_time_ns()
                        scores=reader.evaluate(text)
                        x,y=[scores.decide(a) for a in ALPHAS]
                        times.append((time.process_time_ns()-tic)/1.e6)
                        assert x==y and isinstance(scores.costs,EventCosts)
                        expect=(True,8*w,int.from_bytes(data,'big') if data is not None else None,('events',))
                        ok=(x.detected,x.bits,x.value,x.channels)==expect
                        counts[tag+'_'+('correct' if ok else 'wrong' if x.detected else 'refused')]+=1
            groups.append(dict(seed=seed,width=w,counts=dict(counts),
                               ms=np.percentile(times,[50,95,99]).tolist()))
            print(seed,w,dict(counts),round(groups[-1]['ms'][1],3),flush=True)
        out.write_text(json.dumps(groups,indent=2)+"\n")


if __name__=="__main__":
    {"null":null,"positive":positive}[sys.argv[1]](Path(sys.argv[2]))
