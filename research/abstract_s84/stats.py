"""Descriptive paired results. Unit of resampling is an article, never a seed."""
from pathlib import Path
import json
import numpy as np
from scipy.stats import binomtest

HERE=Path(__file__).parent


def load(name):
    return json.loads((HERE/'evidence'/name).read_text())


def estimate(items):
    values=np.asarray(items, dtype=float)
    means=values.mean(axis=1)
    rng=np.random.default_rng(842701)
    interval=np.quantile(rng.choice(means,(10000,len(means))).mean(axis=1),[.025,.975])
    return dict(correct=int(values.sum()),total=values.size,articles=len(means),
                fraction=round(float(values.mean()),4),interval=interval.round(4).tolist())


def joint(group,field):
    outputs={}
    for task in group[0]['read']:
        bydoc={}
        for d in group:
            y=d['read']
            bydoc.setdefault(d['id'],[]).append(y['clean'].get(field)==d['value']==y[task].get(field))
        outputs[task]=estimate(list(bydoc.values()))
    return outputs


def retold(rows,grades):
    ok={r['id'] for r in grades if r['flow'] and r['main']}
    results={}
    for m in ['regular','words','meaning','both']:
        n=len(rows)
        hits=[d['predictions'][m]==d['value'] for d in rows]
        k=sum(hits)
        lo,hi=binomtest(k,n).proportion_ci(method='wilson')
        results[m]=dict(correct=k,total=n,interval=[round(lo,4),round(hi,4)],
                        quality=len(ok),joint=sum(d['id'] in ok and hit for d,hit in zip(rows,hits)))
    return results


def main():
    rows=load('trials.json')
    assert len(rows)==288
    stats={}
    for m in ['sum','first','plain','blind','lexical']:
        group=[d for d in rows if d['method']==('sum' if m=='lexical' else m)]
        stats[m]=joint(group,'lexical' if m=='lexical' else 'value')
    for b in [4,8]:
        group=[d for d in load('rate.json') if d['bits']==b]
        for d in group:
            d['read']={k:{'value':v} for k,v in d['read'].items()}
        stats[str(b)]=joint(group,'value')
    for name in ('retrieval','replication','dense_retrieval'):
        if name=='dense_retrieval':
            g=json.loads((HERE/'dense_grades.json').read_text())
            grades=[d for d in g if d['method']=='dense']
        else:
            grades=[d for d in load('grades.json') if d['method']==name]
        stats[name]=retold(load(name+'.json'),grades)
    (HERE/'statistics.json').write_text(json.dumps(stats,indent=2)+'\n')
    for method,s in stats.items():
        print(method,{k:v['correct'] for k,v in s.items()})


if __name__=='__main__':
    main()
