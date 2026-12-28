"""Evaluate H8c on frozen H5c splits, with an independent cache of scores."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np

from research.assignment import heldout as h5
from research.assignment.batch import SEEDS
from research.assignment.design import attacks, Attack
from research.assignment.analysis import summary_blocks, contrast
from research.assignment.uncertainty import paired_bootstrap
from wassermark.evaluation import holm_adjust
from .batch import evaluate_batch

HERE=Path(__file__).parent
PLAN=(('trans_delete',.1),('trans_swap',.05))


def evaluate(data,lang,n,seed,batch=192):
    if data.shape[1]!=2 or len(data)%(2*n) or batch<1:
        raise ValueError('need two equal splits of pairs')
    b=len(data)//n
    rows=data.reshape((b,n,2,data.shape[-1]))
    design=attacks(lang,n,b)
    scores={}
    for i in range(0,b,batch):
        region=slice(i,min(i+batch,b))
        plans={name:Attack(plan.keep[region],plan.positions[region]) for name,plan in design.items()}
        for name,methods in evaluate_batch(rows[region,:,0],rows[region,:,1],seed,plans):
            dest=scores.setdefault(name,{})
            for method,vals in methods.items():
                if method not in dest:
                    dest[method]=np.empty((b,2))
                dest[method][region]=vals
    return scores


def confirm(scores,*,draws=5000):
    comparisons=[]
    data=[]
    for scenario,min_delta in PLAN:
        a,b=[scores[scenario][m] for m in ('U_linear6','U_step6')]
        data.extend((a,b))
        comparisons.append(dict(scenario=scenario,min_delta=min_delta,**contrast(a,b,draws=draws)))
    values=np.stack(data,axis=1)
    c=len(values)//2
    _,_,refit=paired_bootstrap(values[:c,:,0],values[c:],seed=80621,draws=draws,batch=32)
    adjusted=holm_adjust([x['mcnemar']['p'] for x in comparisons])
    for j,(row,p) in enumerate(zip(comparisons,adjusted,strict=True)):
        row['holm_p']=float(p)
        effect=refit[:,j*2]-refit[:,j*2+1]
        q=np.quantile(effect,[.025,.5,.975],axis=0)
        row['recalibrated']=dict(draws=draws,seed=80621,tpr_delta=q[:,1].tolist(),fpr_delta=q[:,0].tolist())
        delta=row['tpr_difference']
        row['passes']=bool(delta['delta']>=row['min_delta']-1.e-14 and delta['lo']>0 and
                           p<.05 and abs(row['fpr_delta'])<=.005+1.e-14)
    simple=contrast(scores['trans']['U_linear6'],scores['trans']['U_step6'],draws=draws)
    passed=all(row['passes'] for row in comparisons) and simple['tpr_difference']['delta']>=-.05-1.e-14
    return dict(language='rus',seed=2027,n=12,alpha=.01,first='U_linear6',second='U_step6',
                passed=bool(passed),comparisons=comparisons,translation=simple)


def run(cache,out,lang,raw,lengths,seeds,batch):
    local=out/lang
    local.mkdir(parents=True,exist_ok=True)
    data,vector_checksum=h5.read(cache,lang)
    for n in lengths:
        for seed in seeds:
            print('scoring',lang,n,seed,flush=True)
            start=time.perf_counter()
            scores=evaluate(data,lang,n,seed,batch)
            if (raw/f'{lang}-{n}-{seed}.npz').exists():
                old=h5.load_scores(raw/f'{lang}-{n}-{seed}.npz')
                if any(set(old[k])!=set(scores[k]) for k in scores):
                    raise ValueError('incompatible score cache, use separate directories')
            h5.save_scores(raw,lang,n,seed,scores)
            if (lang,n,seed)==('rus',12,2027):
                if len(scores['trans']['U_linear6'])!=12000:
                    raise ValueError('wrong primary sample')
                result=confirm(scores)
                result['embeddings_sha256']=vector_checksum
                (local/'confirm.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
                print('primary passed',result['passed'],flush=True)
            h5.publish_csv(local/f'{n}-{seed}.csv',summary_blocks(scores,lang,n,seed))
            print('saved',lang,n,seed,'seconds',round(time.perf_counter()-start,2),flush=True)
    (local/'vectors.sha256').write_text(f'{vector_checksum}  {lang}-paired-embeddings-f32le\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('cache',type=Path)
    p.add_argument('raw',type=Path,help='private cache of H8 scalar scores, separate from H5')
    p.add_argument('--out',type=Path,default=HERE/'results')
    p.add_argument('--languages',nargs='+',default=['rus','qqp','bel','deu','fra','eng'])
    p.add_argument('--lengths',type=int,nargs='+',choices=(8,12,16),default=[12,8,16])
    p.add_argument('--seeds',type=int,nargs='+',choices=SEEDS,default=SEEDS)
    p.add_argument('--batch',type=int,default=192)
    args=vars(p.parse_args())
    for lang in args.pop('languages'):
        run(lang=lang,**args)
