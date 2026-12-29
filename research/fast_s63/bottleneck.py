"""S63-E. Joint blind-grade ceilings and paired comparisons on shared questions."""
from __future__ import annotations

import json
import math
from pathlib import Path

HERE=Path(__file__).parent
SOURCE=HERE.parent/'trace_s49'


def passed(a,b):
    if any(len(x)!=5 or set(x)-{'0','1'} for x in (a,b)):
        raise ValueError("invalid CFLER score")
    ok={name:i==j=='1' for name,i,j in zip('CFLER',a,b,strict=True)}
    return {**ok,'S':ok['C'] and ok['F'],'T':ok['L'] and ok['E'] and ok['R'],
            'except_E':all(ok[k] for k in 'CFLR'),'full':all(ok.values())}


def paired(a,b):
    if len(a)!=len(b) or not a:
        raise ValueError("complete pairs required")
    labels=('00','01','10','11')
    return {c:[i for i,(l,r) in enumerate(zip(a,b),1) if str(int(l))+str(int(r))==c] for c in labels}


def exact(t):
    x,y=len(t['01']),len(t['10'])
    n=x+y
    return min(1.,2.*sum(math.comb(n,k) for k in range(min(x,y)+1))/(2**n))


def holm(p):
    items=sorted(p,key=p.get)
    result={}
    best=0.
    for i,k in enumerate(items):
        best=min(1.,max(best,(len(items)-i)*p[k]))
        result[k]=best
    return result


def inputs():
    result={}
    for name,file,key,style in [('Fast7','paired','fast','existing'),('AR7','paired','ar','existing'),
                                ('Fast15','fastcpu','fast','existing'),('AR4','ar4','ar4','existing'),
                                ('AR4compact','ar4','ar4','compact')]:
        d=json.loads((SOURCE/f"quality_{file}.json").read_bytes())
        items=[]
        for i in range(1,13):
            label=f"{key}-en-{i:02d}-{style}"
            items.append(passed(*(d[r]['rows'][label]['marks'] for r in ('1','2'))))
        result[name]={k:[v[k] for v in items] for k in items[0]}
    return result


def results():
    groups,contrasts={},{}
    inputs_by_model=inputs()
    fast=inputs_by_model['Fast7']
    for name,group in inputs_by_model.items():
        groups[name]=dict(counts={k:sum(l) for k,l in group.items()},
                          cross=paired(group['S'],group['T']))
        if name!='Fast7':
            contrasts[name]={r:paired(fast[r],group[r]) for r in ('F','S','T')}
    p={k:exact(c) for k,c in contrasts['AR7'].items()}
    return dict(groups=groups,versus_fast7=contrasts,exact=p,holm=holm(p))


if __name__=="__main__":
    r=results()
    (HERE/'bottleneck.json').write_text(json.dumps(r,sort_keys=True,indent=2)+'\n')
    for section in ['groups','versus_fast7']:
        for name,data in r[section].items():
            if section=='groups':
                print(name,data['counts'],{k:len(v) for k,v in data['cross'].items()})
            else:
                print(name,{r:{k:len(v) for k,v in d.items()} for r,d in data.items()})
    print('paired',r['exact'],r['holm'])
