"""Apply the precommitted 2-class S11 reader on all B6 controls with fresh keys."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import time
import numpy as np
from scipy.stats import binomtest

from research.joint_payload.negative import ALPHAS, load
from research.walsh_clock.r2s import secret
from wassermark.prose_payload import ProsePayload, select
from wassermark.wordcode import MIN_WORDS, words
from .score import event_data

HERE=Path(__file__).parent
KEYS=(3461,3467,3469)


def profiles():
    info=json.loads((HERE/'pilot.json').read_bytes())
    return {name:tuple(map(tuple,t)) for name,t in info['tables'].items()}


def fixed_scores(reader,tables,text):
    if len(words(text))<MIN_WORDS:
        return reader.candidates(text)
    z,channels=event_data(reader,text)
    return {0:z,**{b:d.decode(tables)[0] for b,d in channels.items()}}


def run(corpus,tok,out,smoke=False):
    meta=json.loads((HERE.parent/'false_positive/data.json').read_bytes())
    raw=corpus.read_bytes()
    if hashlib.sha256(raw).hexdigest()!=meta['data_sha256']:
        raise ValueError('control mismatch')
    rows=list(map(json.loads,raw.splitlines()))
    if smoke:
        rows=rows[:64]
    tokenizer=load(tok)
    tables=profiles()['by_word']
    results=dict(data=meta['data_sha256'],keys=KEYS,tables=tables,groups=[])
    for key in KEYS:
        reader=ProsePayload(tokenizer,secret(key))
        for group in meta['groups']:
            times=[]
            counts={str(a):Counter() for a in ALPHAS}
            for r in rows:
                t0=time.process_time_ns()
                pred=fixed_scores(reader,tables,r[group])
                decisions=[select(pred,alpha=a) for a in ALPHAS]
                times.append((time.process_time_ns()-t0)/1e6)
                for a,d in zip(ALPHAS,decisions,strict=True):
                    if d.detected:
                        counts[str(a)][d.bits]+=1
            g=dict(key=key,group=group,n=len(rows),median_ms=float(np.median(times)),
                   p95_ms=float(np.percentile(times,95)))
            print(key,group,round(g['median_ms'],3),round(g['p95_ms'],3),end=' ')
            if smoke:
                print(len(times),flush=True)
                continue
            for a in ALPHAS:
                n=len(rows)
                hits=counts[str(a)].total()
                pv=binomtest(hits,n,a,alternative='greater').pvalue
                g[str(a)]=dict(hits=hits,width=counts[str(a)],
                    interval=list(binomtest(hits,n).proportion_ci()),bonferroni=min(1.,24*pv))
            print({k:v.total() for k,v in counts.items()},flush=True)
            results['groups'].append(g)
    if not smoke:
        results['gate']=all(g[str(a)]['bonferroni']>=.05 and g['p95_ms']<=30
                            for g in results['groups'] for a in ALPHAS)
        out.write_text(json.dumps(results,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('corpus','tok','out'):
        p.add_argument(name,type=Path)
    p.add_argument('--smoke',action='store_true')
    run(**vars(p.parse_args()))
