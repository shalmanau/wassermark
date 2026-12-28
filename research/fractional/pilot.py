"""Exploratory fractional positions on the same Multi30K validation groups as H7."""
from __future__ import annotations

import argparse
from itertools import product
import json
from pathlib import Path
from time import process_time

import numpy as np
from scipy.special import ndtr

from wassermark.assignment import slot_key
from wassermark.fractional import detect, mark, place_rows, position_map, read_rows, represent
from research.smooth.pilot import ALPHAS, COUNT, N, SEEDS, LABELS, edits

SPECS = {
    f'{geom}_{shape}{size}': (geom,shape,size,True)
    for geom,shape,size in product('UR',('linear','step'),(3,6,10,15))
}
SPECS.update({f'left{size}': ('R','left',size,False) for size in (3,6)})


def synthetic(draws=50000):
    """Fixed geometric inputs, four correlated statistics, fresh draw per trial."""
    rng=np.random.default_rng(954432)
    x=rng.normal(size=(12,16))+rng.normal(size=(1,16))
    weights=[]
    names=[]
    for geom,shape,m in product('UR',('linear','step'),(9,12)):
        y=represent(x[:m],geom)
        c=position_map(m,6,shape)
        a=(c-c.mean(axis=0)).T@y
        weights.append(a.ravel()/np.linalg.norm(a))
        names.append(f'{geom}_{shape}_m{m}')
        if geom=='U':
            np.testing.assert_allclose(np.linalg.norm(a),np.linalg.norm(c-c.mean(0)),atol=1.e-11)
    z=rng.normal(size=(draws,len(weights[0])))@np.stack(weights).T
    out={}
    for name,v in zip(names,z.T,strict=True):
        hits=(ndtr(-v[:,None])<=ALPHAS).sum(axis=0)
        if abs(v.std()-1.)>.03 or abs(v.mean())>.035:
            raise ArithmeticError('null moments out of range')
        for h,a in zip(hits,ALPHAS,strict=True):
            if abs(h-draws*a)>5*np.sqrt(draws*a*(1-a)):
                raise ArithmeticError('null tail out of range')
        out[name]=dict(mean=float(v.mean()),sd=float(v.std()),draws=draws,alpha=ALPHAS,hits=hits.tolist())
    return out


def evaluate(root):
    data={name:np.load(root/f'{name}.npy',allow_pickle=False)[:COUNT*N].reshape(COUNT,N,384)
          for name in ('en','de','fr','alt')}
    masks,shuffles,swaps=edits()
    base=np.arange(N)
    records=[]
    timing={'U_place':[],'U_read':[],'R_place':[],'R_read':[]}
    for seed in SEEDS:
        keys={k:slot_key(seed,k,384) for k in (3,6,10,15)}
        scores={label:{m:np.ones((COUNT,2)) for m in SPECS} for label in LABELS}
        invalid={label:{m:np.zeros(2,dtype=int) for m in SPECS} for label in LABELS}
        for i,x in enumerate(data['en']):
            source={g:represent(x,g) for g in 'UR'}
            orders={}
            for name,(g,kind,k,center) in SPECS.items():
                a=source[g]
                order=None if a is None else place_rows(a,keys[k],kind)
                if order is not None and read_rows(a[order],keys[k],kind,center=center) is None:
                    order=None
                if order is not None and not np.array_equal(np.sort(order),base):
                    raise AssertionError('composition changed')
                orders[name]=order
            for geo in 'UR':
                t=process_time()
                order=mark(x,keys[6],geometry=geo)
                t1=process_time()
                det=detect(x[order if order is not None else base],keys[6],geometry=geo)
                t2=process_time()
                timing[geo+'_place'].append(1000*(t1-t))
                timing[geo+'_read'].append(1000*(t2-t1))
                if order is not None:
                    np.testing.assert_array_equal(order,orders[geo+'_linear6'])
                    np.testing.assert_allclose(det.z,read_rows(source[geo][order],keys[6]),atol=1.e-9)
            for label in LABELS:
                field={'delete':'en','de_delete':'de','shuffle':'en','adj':'en','de_adj':'de'}.get(label,label)
                def edit(a):
                    if label.endswith('delete'):
                        return a[~np.isin(a,masks[i])]
                    if label.endswith('adj'):
                        return a[swaps[i]]
                    return a[shuffles[i]] if label=='shuffle' else a
                retained=np.sort(edit(base))
                y=data[field][i,retained]
                vectors={g:represent(y,g) for g in 'UR'}
                for name,(g,kind,k,center) in SPECS.items():
                    a=vectors[g]
                    for j,order in enumerate((base,orders[name])):
                        if order is None or a is None:
                            invalid[label][name][j]+=1
                            continue
                        sub=edit(order)
                        if not np.array_equal(np.sort(sub),retained):
                            raise AssertionError('different items retained')
                        z=read_rows(a[np.searchsorted(retained,sub)],keys[k],kind,center=center)
                        if z is None:
                            invalid[label][name][j]+=1
                        else:
                            scores[label][name][i,j]=ndtr(-z)
        for label,methods in scores.items():
            for method,vals in methods.items():
                skips=invalid[label][method].tolist()
                for alpha in ALPHAS:
                    fp,tp=(vals<=alpha).sum(axis=0).tolist()
                    records.append(dict(seed=seed,condition=label,method=method,alpha=alpha,
                                        n=COUNT,tp=tp,fp=fp,skip_negative=skips[0],skip_marked=skips[1]))
        print('finished',seed,flush=True)
    means={m:{l:np.mean([r['tp']/COUNT for r in records if r['method']==m and
                         r['alpha']==.01 and r['condition']==l]).item() for l in LABELS} for m in SPECS}
    gate={}
    for g in 'UR':
        linear=means[g+'_linear6']
        step=means[g+'_step6']
        advantage=sum(linear[c]-step[c] for c in ('de_adj','de_delete'))/2
        ok=linear['de']>=.85 and linear['de_delete']>=.45 and linear['de_adj']>=.45 and linear['shuffle']<=.05
        gate[g]=dict(passed=ok,advantage=advantage,interpolation_goal=advantage>=.05)
    return dict(gate=gate,means=means,results=records,
                median_ms_cpu={k:float(np.median(v)) for k,v in timing.items()})


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    checks=synthetic()
    results=evaluate(args.root)
    print(results['gate'])
    results['checks']=checks
    args.output.write_text(json.dumps(results,indent=2,allow_nan=False)+'\n')
