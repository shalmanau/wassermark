"""Preregistered H7 validation, baselines and null checks."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from time import process_time

import numpy as np
from scipy.integrate import quad
from scipy.special import ndtr

from wassermark.edges import edge_key,edge_scores,exact,greedy,path_z,reorder_scores
from wassermark.smooth import smooth_key,smooth_log,smooth_reference
from wassermark.assignment import assign_items,calibrated_pvalue,slot_scores
from wassermark.semantic import detect_order,order_key,watermark_order
from research.smooth.pilot import ALPHAS,COUNT,N,SEEDS,LABELS,edits


def moments(k):
    def density(x):
        return k*math.exp(-x*x/2)*ndtr(x)**(k-1)/math.sqrt(2*math.pi)
    mean,second=[quad(lambda x:x**r*density(x),-12,12,epsabs=1.e-11)[0] for r in (1,2)]
    return mean,second-mean*mean


def synthetic(n=12,draws=20000,negative=50000):
    rng=np.random.default_rng(53561)
    mean,var=np.sum([moments(k) for k in range(1,n)],axis=0)
    sigma=(n-1)/math.sqrt(n)
    mean/=sigma
    var=(var-(n-1)/n)/(sigma*sigma)
    raw=rng.normal(size=(draws,n,n))
    z=path_z(reorder_scores(raw,greedy(raw)))
    se_mean=math.sqrt(var/draws)
    se_var=float((((z-z.mean())**2).std(ddof=1))/math.sqrt(draws))
    out={'size':n,'samples':draws,'predicted_mean':mean,'predicted_variance':var,
         'observed_mean':z.mean(),'observed_variance':z.var(ddof=1),
         'mean_z':(z.mean()-mean)/se_mean,'variance_z':(z.var(ddof=1)-var)/se_var}
    if max(abs(out['mean_z']),abs(out['variance_z']))>5:
        raise ArithmeticError('moment test failed')
    p=ndtr(-path_z(rng.normal(size=(negative,n,n))))
    out['null']={}
    for alpha in ALPHAS:
        err=(np.mean(p<=alpha)-alpha)/math.sqrt(alpha*(1-alpha)/negative)
        out['null'][str(alpha)]={'hits':int((p<=alpha).sum()),'count':negative,'z':err}
        if abs(err)>5:
            raise ArithmeticError('null test failed')
    return out


def evaluate(root):
    data={name:np.load(root/f'{name}.npy',allow_pickle=False)[:COUNT*N].reshape(COUNT,N,384)
          for name in ('en','de','fr','alt')}
    masks,shuffles,swaps=edits()
    refs={(m,profile):smooth_reference(m,N,profile) for m in (9,12) for profile in ('iid','ma1')}
    records=[]
    timing={'table':[],'G_path':[],'X_path':[],'z':[]}
    base=np.arange(N)
    for seed in SEEDS:
        q=edge_key(seed,384)
        g=order_key(seed,384)
        key=smooth_key(seed,N,384,'iid')
        ma=smooth_key(seed,N,384,'ma1')
        orders=[]
        for i,x in enumerate(data['en']):
            t=process_time()
            s=edge_scores(x,q)
            t1=process_time()
            greedy_perm=greedy(s)
            t2=process_time()
            exact_perm=exact(s)
            t3=process_time()
            for name,total in [('table',t1-t),('G_path',t2-t1),('X_path',t3-t2)]:
                timing[name].append(total*1.e3)
            row={'unmarked':base,'G':greedy_perm,'X':exact_perm,
                 'rank':watermark_order(x,g),'W':assign_items(x,key),'M':assign_items(x,ma)}
            for v in row.values():
                if not np.array_equal(np.sort(v),base):
                    raise ValueError('lost item or abstention, retain and inspect before reporting')
            orders.append(row)
        for label in LABELS:
            field={'delete':'en','de_delete':'de','shuffle':'en','adj':'en','de_adj':'de'}.get(label,label)
            p={k:[] for k in ('G','G_raw','X','X_raw','W_dp','W_diag','M_dp','rank')}
            for i,(y,perms) in enumerate(zip(data[field],orders,strict=True)):
                def edit(a):
                    if label.endswith('delete'):
                        return a[~np.isin(a,masks[i])]
                    if label.endswith('adj'):
                        return a[swaps[i]]
                    return a[shuffles[i]] if label=='shuffle' else a
                current={name:edit(a) for name,a in perms.items()}
                kept=np.sort(current['unmarked'])
                assert all(np.array_equal(kept,np.sort(a)) for a in current.values())
                s=edge_scores(y[kept],q)
                if s is None:
                    raise ValueError('unexpected degeneracy')
                selected={}
                for method in ('unmarked','G','X'):
                    sub=reorder_scores(s,np.searchsorted(kept,current[method]))
                    t=process_time()
                    z=path_z(sub)
                    timing['z'].append((process_time()-t)*1.e3)
                    selected[method]=(ndtr(-z),ndtr(-path_z(sub,center=False)))
                for method in ('G','X'):
                    for j,suffix in enumerate(('','_raw')):
                        p[method+suffix].append([selected[t][j] for t in ('unmarked',method)])
                p['rank'].append([detect_order(y[current[t]],g).pvalue for t in ('unmarked','rank')])
                for method,k,profile in [('W',key,'iid'),('M',ma,'ma1')]:
                    scores=np.stack([slot_scores(y[current[t]],k) for t in ('unmarked',method)])
                    p[method+'_dp'].append(calibrated_pvalue(smooth_log(scores,profile),refs[len(kept),profile]))
                    if method=='W':
                        p['W_diag'].append(ndtr(-np.trace(scores,axis1=-2,axis2=-1)/math.sqrt(len(kept))))
            for method,vals in p.items():
                for alpha in ALPHAS:
                    fp,tp=(np.asarray(vals)<=alpha).sum(axis=0).tolist()
                    records.append(dict(seed=seed,condition=label,method=method,alpha=alpha,
                                        n=COUNT,tp=tp,fp=fp))
        print('finished',seed,flush=True)
    primary={}
    for method in ('G','X'):
        rates={r['condition']:r['tp']/COUNT for r in records
               if r['method']==method and r['seed']==2027 and r['alpha']==.01}
        primary[method]={'tpr':rates,'passed':rates['en']>=.9 and rates['de']>=.4 and
                         rates['de_delete']>=.2 and rates['shuffle']<=.05}
    return {'gate':primary,'results':records,
            'median_cpu_ms':{k:float(np.median(v)) for k,v in timing.items()}}


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('target',type=Path)
    a=p.parse_args()
    checks=synthetic()
    print(checks,flush=True)
    results=evaluate(a.root)
    results['checks']=checks
    a.target.write_text(json.dumps(results,indent=2)+'\n')
    print(results['gate'],results['median_cpu_ms'],flush=True)
