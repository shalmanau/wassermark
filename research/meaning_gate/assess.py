"""Research-only out-of-document splits on earlier assistant ratings."""
from pathlib import Path
import sys
import json
from collections import Counter
import math
import numpy as np
from scipy.special import expit
from research.meaning_order.rank import features,rows,train,auc
from research.meaning_transfer.compare import load


def read(w):
    x={i:(a,b) for i,a,b in map(json.loads,(w/'gate/nli.jsonl').read_text().splitlines())}
    y={i:(a,b) for i,a,b in map(json.loads,(w/'gate/qwen.jsonl').read_text().splitlines())}
    def f(i):
        a,b=x[i]
        (u,m),(v,n)=y[i]
        return dict(nli=min(a,b),balance=abs(a-b),qwen=v-u,
                    norm=v/n-u/m,tokens=n-m)
    return f


def compare(w,kind):
    f=read(w)
    if kind=='order':
        table=list(rows(w,True))
        for r in table:r.update(f(r['group']+'/'+r['key']))
        static=['score','direct','difference','large']
        names=['source','target','kind','cost','score','direct','reverse']
        size=50
    elif kind=='lex':
        table=list(load(w))
        for r in table:r.update(f('j/'+str(r['id'])),ok=r['same']>0 and r['smooth']>0,same=r['same']>0)
        static=['t5','back','s93','s94']
        size=100
    else:
        raw=json.loads(Path('research/meaning_large/report.json').read_text())['sample']
        labels={r['id']:r for r in json.loads(Path('research/meaning_large/review.json').read_text())}
        table=[]
        for r in raw:
            q=labels[r['id']]
            table.append(dict(**r,**f('l/'+r['id']),ok=q['meaning'] and q['natural'] and q['grammar'],same=q['meaning']))
        static=['score']
        size=30
    y=np.array([int(r['ok']) for r in table])
    same=np.array([int(r['same']) for r in table])
    docs=np.array([r['doc'] for r in table])
    def metrics(v,calibrated=False):
        order=np.argsort(-v,kind='stable')
        top=order[:size]
        return dict(auc=round(auc(y,v),6),ok=int(y[top].sum()),meaning=int(same[top].sum()),
                    cutoffs=[(float(c),int((v>=c).sum()),int(y[v>=c].sum())) for c in (.5,.7,.85,.9)] if calibrated else None)
    scores={name:metrics(np.array([r[name] for r in table])) for name in static+['nli','qwen','norm']}
    for cols in ([],['nli','balance'],['qwen','norm','tokens'],['qwen','norm','tokens','nli','balance']):
        def feature(r):
            arr=features(*(r[k] for k in names)) if kind=='order' else [float(r[k]) for k in static]
            for k in cols:
                z=r[k]
                if k=='qwen':z=max(-25,min(25,z))
                if k in ('nli','balance'):z=math.log(-z+1e-4) if k=='nli' else math.log(z+1e-4)
                arr.append(z)
            return arr
        x=np.array([feature(r) for r in table])
        held=np.zeros(len(y))
        for doc in sorted(set(docs)):
            test=docs==doc
            b,a=train(x[~test],y[~test])
            held[test]=expit(x[test]@a+b)
        key='ensemble'+('' if not cols else '_'+('_'.join(cols)))
        scores[key]=metrics(held,calibrated=True)
    out=dict(n=len(table),size=size,accepted=int(y.sum()),samples=len(set(docs)),methods=scores)
    print(kind,out['n'],size,out['accepted'],[(k,v['ok'],round(v['auc'],3)) for k,v in scores.items()])
    return out


if __name__=='__main__':
    report={k:compare(Path(sys.argv[1]),k) for k in ('order','lex','beams')}
    Path(sys.argv[2]).write_text(json.dumps(report,indent=2)+'\n')
