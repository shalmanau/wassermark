"""One-sided preregistered tests and rank calibration at persistent fixed keys."""
from collections import Counter
import json
from pathlib import Path
import sys
import numpy as np
from scipy.stats import binomtest
from .compute import HERE,KEYS,GROUPS

LEVELS=(.01,.001)


def calibrated(x,refs):
    out=x.copy()
    for ref in refs:
        out=np.maximum(out,(1+np.searchsorted(np.sort(ref),x,side='right'))/(len(ref)+1))
    return out


def statistics(data):
    n=json.loads((HERE/'data.json').read_bytes())['half']
    assert all(v.shape==(n*2,len(KEYS)) for v in data.values())
    assert all(np.isfinite(v).all() and (v>0).all() and (v<=1).all() for v in data.values())
    rows=[]
    thresholds={}
    for i,key in enumerate(KEYS):
        refs=[data[g][:n,i] for g in GROUPS]
        thresholds[key]={}
        for level in LEVELS:
            k=int((n+1)*level)
            boundaries=[float(np.sort(v)[k-1]) for v in refs]
            thresholds[key][str(level)]=boundaries
        for g in GROUPS:
            x=data[g][n:,i]
            variants=dict(raw=x,own=calibrated(x,[data[g][:n,i]]),hc3=calibrated(x,refs[:2]),
                          all=calibrated(x,refs))
            for level in LEVELS:
                row=dict(group=g,key=key,level=level,n=n)
                cutoff=min(thresholds[key][str(level)])
                assert np.array_equal(variants['all']<=level,(x<=level)&(x<cutoff))
                for label,y in variants.items():
                    count=int(np.sum(y<=level))
                    p=binomtest(count,n,level,alternative="greater").pvalue
                    row[label]=dict(k=count,ci=list(binomtest(count,n).proportion_ci()),p=p,adjusted=min(1.,36*p))
                rows.append(row)
    summary={}
    for r in rows:
        if (r['key'],r['group'],r['level'])==(634817,'human',.01):
            summary['primary']=r
        for arm in ['raw','all']:
            if r[arm]["adjusted"]<.05:
                summary.setdefault("alerts_"+arm,[]).append([r['key'],r['group'],r['level'],r[arm]['k']])
    summary['thresholds']=thresholds
    return dict(summary=summary,records=rows)


def compare(records,thresholds):
    kept={}
    for level in LEVELS:
        for mode in ("raw","hc3","all"):
            c=Counter()
            for r in records:
                if r['arm']!='tracks':
                    continue
                cutoff=thresholds[str(r['key'])][str(level)]
                q=1. if mode=="raw" else min(cutoff[:2]) if mode=="hc3" else min(cutoff)
                c['n']+=1
                for metric in ("clean","worst"):
                    p=r['marks']['rim3-3'][metric]
                    valid=p<=level and p<q
                    c[metric]+=int(valid)
                    c[metric+"_strict"]+=int(valid and r['grade']=="11")
                    c[metric+"_"+r["model"]]+=int(valid)
            assert c["n"]==24
            kept[str(level)+"_"+mode]=dict(c)
    return kept


def run():
    if len(sys.argv)>1:
        root=Path(sys.argv[1])
        if (root/"data.json").read_bytes()!=(HERE/"data.json").read_bytes():
            raise ValueError("Unexpected calibration sources")
        arrays={g:np.load(root/(g+".npy"),allow_pickle=False) for g in GROUPS}
        np.savez_compressed(HERE/"scores.npz",**arrays)
    with np.load(HERE/"scores.npz",allow_pickle=False) as data:
        stats=statistics({g:data[g] for g in GROUPS})
    path=HERE/"results.json"
    path.write_text(json.dumps(stats,indent=2,allow_nan=False)+"\n")
    print(stats["summary"]["primary"],stats["summary"].get("alerts_raw"),stats["summary"].get("alerts_all"))
    print([(a['key'],a['group'],a["raw"]["k"],a["all"]["k"]) for a in stats["records"] if a["level"]==.01])
    scores=HERE.parent/"word_tracks/results.json"
    if scores.exists():
        thresholds=json.loads(path.read_bytes())['summary']['thresholds']
        result=compare(json.loads(scores.read_bytes())['records'],thresholds)
        (HERE/"positive.json").write_text(json.dumps(result,indent=2)+"\n")
        print(result)


if __name__=="__main__":
    run()
