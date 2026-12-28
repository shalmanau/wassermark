"""Score H11 on unaltered H8 and H5 weights, with no new text or encoded IDs."""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
from scipy.linalg import block_diag
from scipy.special import ndtr

from wassermark.assignment import slot_key
from wassermark.smooth import smooth_root, smooth_log
from research.assignment import batch as h5
from research.assignment.analysis import ALPHAS, null_p, metrics
from research.fractional import batch as h8
from wassermark.evaluation import rank_auc

from .edits import EDITS, N, Q, divide, plan

SPECS = ('U_linear6', 'U_step6', 'R_linear6', 'R_step6')
SLOTS = ('W', 'M')
KEYS = h5.SEEDS


def embed(x, g):
    data = h5.project(x, g)
    algos = h5.embed(data)
    marked = {k: (algos[k], data.ok[k]) for k in ('white','raw')+SLOTS}
    k = g[:6]
    for name,pair in h8.place(h8.project(x,k), x,k).items():
        if name in SPECS:
            marked[name] = pair
    return marked


def read_h5(x, g, orders):
    b,m = x.shape[:2]
    n = len(g)
    # Padded columns are never scored. Alignment scores can handle extra
    # rows, but the joint preprocessing routine also computes a square fit.
    if m > n:
        root = block_diag(smooth_root(n,'ma1'), np.eye(m-n))
        key = np.pad(g, ((0,m-n),(0,0)))
        v = h5.project(x,key,root)
    else:
        v = h5.project(x,g)
    stats = {}
    for family,(order,ok) in orders.items():
        if family in SLOTS:
            cells = h5.gather(v.slots[family][:,:,:n], order)
            signal = smooth_log(cells, 'iid' if family=='W' else 'ma1')
            stats[family+'_dp'] = np.where(ok & v.valid[family], signal, h5.SKIP)
        elif family in ('white','raw'):
            z = h5.gather(getattr(v,family), order)
            good = ok & v.ok[family]
            stats[family+'_rank'] = np.where(good,h5.kendall(z),h5.SKIP)
            trend = np.arange(m)-(m-1)/2
            if family == 'white':
                scale = np.linalg.norm(trend)/np.sqrt(1-1/m)
            else:
                h = trend[order.argsort(axis=1)]
                var = np.einsum('bi,bij,bj->b', h, v.gram, h)
                scale = np.sqrt(np.maximum(1.e-24, var))
                good = good & (var > 1.e-24)
            stats[family+'_trend'] = np.where(good,(z@trend)/scale,h5.SKIP)
    return stats


def read(x, g, orders):
    results = read_h5(x,g,orders) if any(k not in SPECS for k in orders) else {}
    if any(k in SPECS for k in orders):
        u = h8.project(x,g[:6])
        for family,(order,ok) in orders.items():
            if family in SPECS:
                z = h8.read(u,order,h8.SPECS[family],x,g[:6])
                results[family] = np.where(ok,z,h5.SKIP)
    return results


def answer(data, g, marked, attack, edit):
    b = len(data)
    identity = np.broadcast_to(np.arange(N), (b,N))
    neg = attack.apply(identity,edit)
    m = neg.shape[1]
    pool = np.sort(neg, axis=1)
    x = h5.gather(data,pool)
    no_mark=(neg.argsort(axis=1).argsort(axis=1),np.ones(b,bool))
    zero=read(x,g,{name:no_mark for name in marked})
    orders={}
    one={}
    for family,(write,ok) in marked.items():
        idx = attack.apply(write,edit)
        if edit == 'excerpt':
            raw = h5.gather(data,idx)
            one.update(read(raw,g,{family:(np.broadcast_to(np.arange(m),(b,m)),ok)}))
        else:
            r = idx.argsort(axis=1).argsort(axis=1)
            if not np.array_equal(h5.gather(pool,r),idx):
                raise ArithmeticError('content depends on embedding')
            orders[family]=(r,ok)
    if orders:
        one=read(x,g,orders)
    if one.keys()!=zero.keys():
        raise AssertionError('missing methods')
    return {k:np.column_stack([zero[k],one[k]]) for k in zero}


def evaluate(groups, masks, seed, batch=128, views=(0,1), edits=EDITS):
    g=slot_key(seed,N,groups.shape[-1])
    out=defaultdict(lambda:defaultdict(list))
    for start in range(0,len(groups),batch):
        stop=start+batch
        data=groups[start:stop]
        marked=embed(data[:,:N,0],g)
        subset=masks[start:stop]
        for j in views:
            for edit in edits:
                for name,rows in answer(data[:,:,j],g,marked,subset,edit).items():
                    out[(j,edit)][name].append(rows)
    return {k:{name:np.vstack(blocks) for name,blocks in methods.items()} for k,methods in out.items()}


def size(edit):
    return {'delete':N-Q,'excerpt':N-Q,'add':N+Q}.get(edit,N)


def trial(root):
    pairs=np.stack([np.load(root/(lang+'.npy'),allow_pickle=False)[:1005] for lang in ('en','de')],axis=1)
    groups=divide(pairs)
    masks=plan('val',len(groups),0)
    rows=[]
    for seed in KEYS:
        for (view,edit),methods in evaluate(groups,masks,seed).items():
            for method,x in methods.items():
                mode,p=null_p(method,x,size(edit),N)
                auc=rank_auc(x[:,1],x[:,0])
                for a in ALPHAS:
                    stat=metrics(p<=a,auc)
                    rows.append(dict(seed=seed,lang=['en','de'][view],edit=edit,method=method,mode=mode,
                                     alpha=a,groups=len(x),skips=(x==h5.SKIP).sum(axis=0).tolist(),**stat))
        print('finished',seed,flush=True)
    by_edit={k:[r for r in rows if r['lang']=='de' and r['method']=='U_linear6' and r['alpha']==.01 and
                r['edit']==k] for k in ('replace','independent')}
    a,b=by_edit.values()
    delta=[x['tpr']-y['tpr'] for x,y in zip(a,b,strict=True)]
    maxfp=max(sum(r['fp'] for r in v) for v in by_edit.values())/(len(groups)*len(KEYS))
    passed=bool(np.mean(delta)>=.1 and np.sum(np.array(delta)>0)>=2 and maxfp<=.04)
    return dict(mean_delta=float(np.mean(delta)),deltas=delta,max_fpr=maxfp,passed=passed,rows=rows)


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('out',type=Path)
    args=p.parse_args()
    result=trial(args.root)
    args.out.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print({k:v for k,v in result.items() if k!='rows'})
