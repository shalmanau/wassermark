"""Aggregate by text set and key; no assumption of independence across keys."""
import argparse
from collections import Counter
import json
from pathlib import Path
import numpy as np
from scipy.stats import binomtest


def holm(tests):
    order=sorted(range(len(tests)),key=lambda i:tests[i]['p'])
    largest=0.
    for j,index in enumerate(order):
        largest=max(largest,min(1.,(len(tests)-j)*tests[index]['p']))
        tests[index]['holm']=largest


def summarize(root,out):
    config=json.loads(Path(__file__).with_name('data.json').read_text())
    output=[]
    groups=config['groups']
    tests=[]
    timing=[]
    for key in [3011,3037,3061]:
        files=root/f'profile-{key}.jsonl'
        rows={g:[] for g in groups}
        with files.open() as f:
            for line in f:
                r=json.loads(line)
                assert r['idx']==len(rows[r['group']])
                rows[r['group']].append(r)
        for group,data in rows.items():
            n=len(data)
            assert n==config['n']
            timing.append(dict(key=key,group=group,ms=np.quantile([r['ms'] for r in data],[.5,.95]).tolist(),
                   words=np.quantile([r['count'] for r in data],[.1,.5,.9]).tolist()))
            for method in data[0]['results']:
                for alpha in [.01,.001]:
                    hits=[r['results'][method] for r in data if r['results'][method][0]<=alpha]
                    k=len(hits)
                    bt=binomtest(k,n,p=alpha)
                    ci=bt.proportion_ci(method='exact')
                    result=dict(key=key,group=group,method=method,alpha=alpha,n=n,fp=k,
                              fpr=k/n,ci95=[float(ci.low),float(ci.high)],
                              spurious_payload=sum(number is not None for p,number,rule in hits),
                              rules=dict(Counter(rule for p,number,rule in hits)))
                    output.append(result)
                    if method=='primary':
                        result['p']=float(binomtest(k,n,p=alpha,alternative='greater').pvalue)
                        tests.append(result)
    assert len(tests)==24
    holm(tests)
    out.write_text(json.dumps(dict(metrics=output,timing=timing),indent=2,allow_nan=False)+'\n')
    for key in [3011,3037,3061]:
        for alpha in [.01,.001]:
            def values(name):
                return [r['fp'] for r in output if r['key']==key and r['method']==name and r['alpha']==alpha]
            print(key,alpha,[(m,values(m))for m in ['primary','uncorrected','old','archive']])
    print('min Holm',min(r['holm'] for r in tests))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('out',type=Path)
    summarize(**vars(p.parse_args()))
