"""Exploratory H5-M: same lists, masks and calibration split as H1b."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from wassermark.edges import edge_key,frame,exact,path_z,reorder_scores
from wassermark.evaluation import empirical_threshold,rank_auc
from .analysis import metrics
from .batch import SEEDS,SKIP,evaluate_batch,gather,optimal
from .design import Attack
from .heldout import save_scores,number

HERE=Path(__file__).parent
H1=HERE.parent/'semantic/results'
CUT=16000
N=12
CAL=CUT//N
COUNT=CAL+(28929-CUT)//N
LEVELS=(.01,.001)


def load(root):
    ref=json.loads((H1/'multi30k.json').read_text())
    got=json.loads((root/'manifest.json').read_text())
    if ref['input']!=got or ref['cut']!=CUT:
        raise ValueError('not the same data as H1b')
    data={}
    for name in ('en','de','fr','alt'):
        a=np.load(root/f'{name}.npy',allow_pickle=False)
        if a.shape!=(28929,384):
            raise ValueError('incomplete vectors')
        data[name]=np.concatenate([a[:CAL*N],a[CUT:CUT+(COUNT-CAL)*N]]).reshape(COUNT,N,384)
    return data


def distortions():
    rng=np.random.default_rng([8867,N])
    shuffled=rng.random((COUNT,N)).argsort(axis=1)
    retained=rng.random((COUNT,N)).argsort(axis=1)[:,:3*N//4]
    keep=np.zeros((COUNT,N),dtype=bool)
    keep[np.arange(COUNT)[:,None],retained]=True
    base=np.broadcast_to(np.arange(N),(COUNT,N))
    full=np.ones_like(keep)
    return {'none':Attack(full,base),'delete':Attack(keep,base[:,:3*N//4]),
            'shuffle':Attack(full,shuffled)}


def evaluate(data,seed,batch=96):
    design=distortions()
    out={}
    def append(label,method,scores):
        out.setdefault(label,{}).setdefault(method,[]).append(scores)
    for i in range(0,COUNT,batch):
        region=slice(i,min(COUNT,i+batch))
        jobs={k:Attack(v.keep[region],v.positions[region]) for k,v in design.items()}
        for name,methods in evaluate_batch(data['en'][region],data['de'][region],seed,jobs,labels=('en','de')):
            for k,value in methods.items():
                append(name,k,value)
        for tag in ('fr','alt'):
            for name,methods in evaluate_batch(data['en'][region],data[tag][region],seed,
                                             {'none':jobs['none']},labels=('en',tag)):
                if name==tag:
                    for k,value in methods.items():
                        append(name,k,value)
    return {k:{name:np.vstack(vals) for name,vals in d.items()} for k,d in out.items()}


def controls(data,seed):
    """H1b assignment (unnormalized centered features) and H7 exact path."""
    from wassermark.assignment import slot_key
    design=distortions()
    q=edge_key(seed,384)
    h=slot_key(seed,N,384)
    base=np.arange(N)
    names={'en':('en','none'),'de':('de','none'),'fr':('fr','none'),'alt':('alt','none'),
           'en_delete':('en','delete'),'de_delete':('de','delete'),'en_shuffle':('en','shuffle')}
    out={name:{k:np.full((COUNT,2),SKIP) for k in ('simple','H7_X')} for name in names}
    for i in range(COUNT):
        x=np.asarray(data['en'][i],dtype=float)
        cols,ok=optimal((x@h.T)[None])
        simple_order=cols[0].argsort()
        u=frame(x)
        best=None if u is None else exact(u@q@u.T) if i>=CAL else base
        for label,(field,noise) in names.items():
            a=design[noise]
            kept=np.flatnonzero(a.keep[i])
            y=np.asarray(data[field][i,kept],dtype=float)
            v=frame(y)
            edge=None if v is None else v@q@v.T
            y-=y.mean(0)
            norm=np.linalg.norm(y)
            def perm(order):
                ids=order[a.keep[i,order]][a.positions[i]]
                return np.searchsorted(kept,ids)
            for k in (0,1):
                if ok[0] and norm>1.e-12:
                    pos=perm(simple_order if k else base)
                    out[label]['simple'][i,k]=(h[:len(y)]*y[pos]).sum()/norm
                if edge is not None and best is not None:
                    out[label]['H7_X'][i,k]=path_z(reorder_scores(edge,perm(best if k else base)))
    return out


def evaluate_modes(scores,seed,base):
    matches=[]
    for label,methods in scores.items():
        prev={'en_shuffle':'shuffle','de_delete':'drop_de','en_delete':'drop_en'}.get(label,label)
        for name,x in methods.items():
            test=x[CAL:]
            auc=rank_auc(test[:,1],test[:,0])
            for alpha in LEVELS:
                t=empirical_threshold(x[:CAL,0],alpha)
                report=metrics(test>t,auc)
                prior={'simple':'assign','raw_rank':'raw','white_rank':'whiten','raw_trend':'trend'}.get(name)
                same=None
                if prior:
                    old=base[(prev,seed,prior,alpha)]
                    same=(report['tp']==int(old['tp']) and report['fp']==int(old['fp']))
                    if not same:
                        print('audit',prev,seed,prior,alpha,'prior',old['tp'],old['fp'],
                              'now',report['tp'],report['fp'],flush=True)
                    matches.append(same)
                yield dict(seed=seed,n=N,ncal=CAL,n_test=len(test),condition=label,method=name,
                           alpha=alpha,threshold_gt=t,**report,overlap_matches=same)
    if len(matches)!=56 or not all(matches):
        raise AssertionError('inspect numerical differences from H1b before reporting')


def run(root,raw,out):
    base={}
    with (H1/'multi30k.csv').open() as fp:
        for row in csv.DictReader(fp):
            if row['policy']=='empirical' and int(row['n'])==N:
                base[(row['condition'],int(row['seed']),row['method'],float(row['alpha']))]=row
    data=load(root)
    rows=[]
    for seed in SEEDS:
        t=perf_counter()
        scores=evaluate(data,seed)
        for name,d in controls(data,seed).items():
            scores[name].update(d)
        # Calibration uses only unmarked scores. Drop the unused counterfactual
        # positives in the private scalar cache so no downstream code can reuse them.
        for methods in scores.values():
            for x in methods.values():
                x[:CAL,1]=SKIP
        save_scores(raw,'multi30k',N,seed,scores)
        records=list(evaluate_modes(scores,seed,base))
        rows+=records
        print(seed,'seconds',round(perf_counter()-t,2),'rows',len(records),flush=True)
    with out.open('w') as stream:
        writer=csv.DictWriter(stream,fieldnames=rows[0].keys(),lineterminator='\n')
        writer.writeheader()
        for row in rows:
            writer.writerow({k:number(v) for k,v in row.items()})


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('root','raw','out'):
        p.add_argument(name,type=Path)
    run(**vars(p.parse_args()))
