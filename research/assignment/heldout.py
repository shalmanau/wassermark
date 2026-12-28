"""Reproduce the fixed H5c comparison from frozen embeddings and split IDs."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import time
from itertools import chain

import numpy as np

from .analysis import confirm,summary_blocks
from .batch import SEEDS,evaluate_batch
from .design import Attack,attacks,manifest,row_order

HERE=Path(__file__).parent
COLUMNS=('lang n seed scenario method mode alpha m lists skip_neg skip_pos threshold_gt fp tp '
         'fpr tpr fpr_lo fpr_hi fpr_upper_one_sided tpr_lo tpr_hi auroc expected_fp expected_tp').split()


def read(cache,lang):
    base=cache/lang
    spec=json.loads((HERE/'ids'/f'{lang}.json').read_text())
    actual=json.loads((base/'manifest.json').read_text())
    if actual!={**spec,'encoder':'quint8-avx2-single-v1'}:
        raise ValueError(f'wrong input manifest {lang}')
    total=spec['pairs']
    if spec['per_split']*2!=total or spec['lang']!=lang:
        raise ValueError('bad partition')
    recorded=json.loads((HERE/'partitions.json').read_text())[lang]
    if manifest(lang,total)!=recorded:
        raise ValueError('split or distortions changed')
    idx=row_order(lang,total)
    if not np.array_equal(np.sort(idx),np.arange(total)):
        raise ValueError('invalid permutation')
    inv=np.argsort(idx)
    # Scatter each block once, avoiding a second corpus in RAM.
    x=np.empty((total,2,384),dtype=np.float32)
    h=hashlib.sha256()
    for offset in range(0,total,768):
        f=base/f'vectors-{offset:06}.npy'
        a=np.load(f,allow_pickle=False)
        if a.shape!=(min(768,total-offset),2,384) or not np.allclose(np.linalg.norm(a,axis=2),1.,atol=1.e-5):
            raise ValueError(f'invalid {f.name}')
        h.update(np.asarray(a,dtype='<f4').tobytes())
        x[inv[offset:offset+len(a)]]=a
    return x,h.hexdigest()


def evaluate(data,lang,n,seed,batch=192):
    if data.shape[1]!=2 or len(data)%(2*n) or batch<1:
        raise ValueError('need two equal splits of pairs')
    b=len(data)//n
    rows=data.reshape((b,n,2,data.shape[-1]))
    design=attacks(lang,n,b)
    scores={}
    for i in range(0,b,batch):
        region=slice(i,min(b,i+batch))
        plans={name:Attack(plan.keep[region],plan.positions[region]) for name,plan in design.items()}
        for name,methods in evaluate_batch(rows[region,:,0],rows[region,:,1],seed,plans):
            dest=scores.setdefault(name,{})
            for method,vals in methods.items():
                if method not in dest:
                    dest[method]=np.empty((b,2))
                dest[method][region]=vals
    return scores


def number(x):
    return format(x,'.11g') if isinstance(x,float) else x


def save_scores(out,lang,n,seed,scores):
    out.mkdir(parents=True,exist_ok=True)
    file=out/f'{lang}-{n}-{seed}.npz'
    temp=file.with_suffix('.partial.npz')
    flat={s+'__'+k:v for s,methods in scores.items() for k,v in methods.items()}
    np.savez_compressed(temp,**flat)
    temp.replace(file)


def load_scores(file):
    scores={}
    with np.load(file,allow_pickle=False) as data:
        for name in data.files:
            s,k=name.split('__',1)
            scores.setdefault(s,{})[k]=data[name]
    return scores


def publish_csv(out,rows):
    temp=out.with_suffix('.partial.csv')
    with temp.open('w',newline='') as fp:
        table=csv.DictWriter(fp,COLUMNS,lineterminator='\n')
        table.writeheader()
        for row in rows:
            if row.keys()!=set(COLUMNS):
                raise ValueError('unexpected fields in summary')
            table.writerow({k:number(v) for k,v in row.items()})
    temp.replace(out)


def run(cache,out,lang,raw,lengths,seeds,batch):
    local=out/lang
    local.mkdir(parents=True,exist_ok=True)
    data,vector_checksum=read(cache,lang)
    for n in lengths:
        for seed in seeds:
            print('scoring',lang,n,seed,flush=True)
            tic=time.perf_counter()
            scores=evaluate(data,lang,n,seed,batch)
            save_scores(raw,lang,n,seed,scores)
            if (lang,n,seed)==('rus',12,2027):
                if len(scores['trans']['W_dp'])!=12000:
                    raise ValueError('wrong primary sample')
                result=confirm(scores)
                result['embeddings_sha256']=vector_checksum
                (local/'confirm.json').write_text(json.dumps(result,indent=2)+'\n')
                print('primary passed',result['passed'],flush=True)
            publish_csv(local/f'{n}-{seed}.csv',summary_blocks(scores,lang,n,seed))
            print('saved',lang,n,seed,'seconds',round(time.perf_counter()-tic,2),flush=True)
    (local/'vectors.sha256').write_text(f'{vector_checksum}  {lang}-paired-embeddings-f32le\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('cache',type=Path)
    p.add_argument('raw',type=Path,help='private cache of scalar scores')
    p.add_argument('--out',type=Path,default=HERE/'results')
    p.add_argument('--languages',nargs='+',default=['rus','qqp','bel','deu','fra','eng'])
    p.add_argument('--lengths',type=int,nargs='+',choices=(8,12,16),default=[12,8,16])
    p.add_argument('--seeds',type=int,nargs='+',choices=SEEDS,default=SEEDS)
    p.add_argument('--batch',type=int,default=192)
    args=vars(p.parse_args())
    for lang in args.pop('languages'):
        run(lang=lang,**args)
