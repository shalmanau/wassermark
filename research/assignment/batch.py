"""Vectorized H5c analysis. Single-example public API remains the reference.

Inputs share the same source identities across methods. Each retained item is
normalized before scoring. A very negative finite score denotes an abstention,
never an omitted test case. No choices depend on held-out detector values.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
from scipy.optimize import linear_sum_assignment

from wassermark.smooth import smooth_log, smooth_root
from wassermark.assignment import slot_key
from wassermark.linear import score as linear_score

SKIP = -1.e100
SEEDS = (2027,2039,2053)


def gather(x,indices):
    """Gather per-list rows. x is (batch,m,...) and indices is (batch,k)."""
    return x[np.arange(len(x))[:,None],indices]


def optimal(s):
    """Optimal column per row, testing for ties via alternating cycles.

    For a selected i -> c_i, an edge i -> j has cost S[i,c_i]-S[i,c_j].
    Every other assignment is a disjoint union of alternating cycles or
    paths ending in an unassigned column. Collapse unused columns to a
    single extra vertex with zero-cost edges to all rows. Then the cheapest
    nonempty cycle gives the gap to the second-best matching. A near-zero
    gap triggers the same abstention rule as the public implementation.
    """
    s=np.asarray(s,dtype=np.float64)
    if s.ndim!=3 or not np.isfinite(s).all():
        raise ValueError('need finite batches of match matrices')
    b,m,n=s.shape
    if not b or m<2 or n<m:
        raise ValueError('H5c assumes 2 <= m <= n')
    cols=np.empty((b,m),dtype=int)
    for i,score in enumerate(s):
        _,cols[i]=linear_sum_assignment(score,maximize=True)
    mine=np.take_along_axis(s,cols[:,:,None],axis=-1)[:,:,0]
    p=m+int(n>m)
    dist=np.zeros((b,p,p))
    dist[:,:m,:m]=mine[:,:,None]-np.take_along_axis(s,cols[:,None,:],axis=-1)
    if n>m:
        spare=np.ones((b,n),dtype=bool)
        spare[np.arange(b)[:,None],cols]=False
        dist[:,:m,m]=mine-np.where(spare[:,None,:],s,-np.inf).max(axis=-1)
    dist[:,np.arange(p),np.arange(p)]=np.inf
    for v in range(p):
        dist=np.minimum(dist,dist[:,:,v:v+1]+dist[:,v:v+1,:])
    gap=np.diagonal(dist,axis1=-2,axis2=-1).min(-1)
    return cols,gap>1e-10*np.maximum(1.,np.abs(mine.sum(-1)))


def normalized(x):
    x=np.asarray(x,dtype=np.float64)
    if x.ndim!=3 or min(x.shape)<1 or not np.isfinite(x).all():
        raise ValueError('expected finite batch of vectors')
    scale=np.linalg.norm(x,axis=2,keepdims=True)
    ok=scale.min(axis=(1,2))>np.finfo(float).tiny
    return x/np.where(scale>np.finfo(float).tiny,scale,1.),ok


def distinct(x):
    return np.diff(np.sort(x),axis=-1).min(-1)>1.e-10*np.maximum(1.,np.abs(x).max(-1))


def kendall(x):
    i,j=np.triu_indices(x.shape[-1],1)
    return -(x[:,i]>x[:,j]).sum(axis=1).astype(float)


@dataclass
class Features:
    raw: np.ndarray
    white: np.ndarray
    slots: dict
    gram: np.ndarray
    ok: dict
    cols: dict
    valid: dict


def project(batch,key,root=None):
    """Compute unit-row W and R projections once, before applying permutations."""
    x,good=normalized(batch)
    b,m,d=x.shape
    n=len(key)
    if not 2<=m<=n or key.shape!=(n,d) or m>d+1:
        raise ValueError('invalid dimensions')
    if root is None:
        root=smooth_root(n,'ma1')
    y=x-x.mean(1,keepdims=True)
    gram=y@y.transpose(0,2,1)
    eig,q=np.linalg.eigh(gram)
    floor=(np.finfo(float).eps*max(m,d)*math.sqrt(m))**2
    full=good & (eig[:,1]>np.maximum(1.e-12*eig[:,-1],floor))
    inv=(q[:,:,1:]/np.sqrt(np.where(full[:,None],eig[:,1:],1.))[:,None,:]) @ q[:,:,1:].transpose(0,2,1)
    projections=y@key.T
    white=(inv@projections)/math.sqrt(1-1/m)
    # Forming Y Y^T squares the condition number. Fall back to the public
    # SVD near the rank boundary rather than letting an ill-conditioned
    # Gram matrix turn an abstention into a strong positive.
    near=np.flatnonzero(good & (eig[:,1]<=np.maximum(1.e-8*eig[:,-1],16*floor)))
    for i in near:
        u,s,vt=np.linalg.svd(y[i],full_matrices=False)
        full[i]=s[m-2]>max(1.e-6*s[0],math.sqrt(floor))
        if full[i]:
            white[i]=((u[:,:m-1]@vt[:m-1])@key.T)/math.sqrt(1-1/m)
    scales=np.linalg.norm(y,axis=2)
    raw=projections/np.where(scales[:,:,None]>0,scales[:,:,None],1.)
    slots={'W':white,'R':raw,'M':white@root}
    ok={'raw':good&distinct(projections[:,:,0]),
        'white':full&distinct(white[:,:,0]*math.sqrt(1-1/m))}
    valid={'W':full,'R':full&(scales.min(-1)>=np.finfo(float).eps),'M':full,
           'raw':good,'white':full}
    cols={}
    for method,s in slots.items():
        cols[method],unique=optimal(s)
        ok[method]=valid[method]&unique
    return Features(projections[:,:,0],white[:,:,0],slots,gram,ok,cols,valid)


def embed(features):
    orders={'raw':features.raw.argsort(axis=1),'white':features.white.argsort(axis=1)}
    orders.update({name:cols.argsort(axis=1) for name,cols in features.cols.items()})
    for name,order in orders.items():
        order[~features.ok[name]]=np.arange(order.shape[1])
        if not (np.sort(order,axis=-1)==np.arange(order.shape[1])).all():
            raise ArithmeticError('an item was altered by embedding')
    return orders


def score(features,orders,source_ok=None,*,linear=False):
    """Larger score = stronger signal. A failed embedding cannot count as a TP."""
    out={}
    def add(name,value,method,extra=True):
        needs_order=name.endswith(('_rank','_refit'))
        ok=(features.ok if needs_order else features.valid)[method] & extra
        if source_ok is not None:
            ok=ok&source_ok[method]
        out[name]=np.where(ok,value,SKIP)
    raw=gather(features.raw,orders['raw'])
    white=gather(features.white,orders['white'])
    m=raw.shape[1]
    add('raw_rank',kendall(raw),'raw')
    add('white_rank',kendall(white),'white')
    w=np.arange(m)-(m-1)/2
    weights=w[orders['raw'].argsort(axis=1)]
    var=np.einsum('bi,bij,bj->b',weights,features.gram,weights,optimize=False)
    add('raw_trend',(raw@w)/np.sqrt(np.maximum(var,1.e-24)),'raw',var>1.e-24)
    add('white_trend',(white@w)*math.sqrt(1-1/m)/np.linalg.norm(w),'white')
    for method,s in features.slots.items():
        ordered=gather(s,orders[method])
        profile='ma1' if method=='M' else 'iid'
        add(method+'_dp',smooth_log(ordered,profile),method)
        if linear and method in ('W','M'):
            add(method+'_linear',linear_score(ordered,profile=profile),method)
        # Diagonal under correlated slots has variance m-1 for full observed
        # prefix of m>=2 slots. All m diagonal terms are in distinct rows.
        variance=m-1 if method=='M' else m
        add(method+'_diag',np.trace(ordered,axis1=-2,axis2=-1)/math.sqrt(variance),method)
        add(method+'_refit',kendall(gather(features.cols[method],orders[method])),method)
    return out


def evaluate_batch(x,y,seed,attacks,*,labels=('en','trans'),linear=False):
    """Yield condition -> {detector: [unmarked, marked] arrays} and order checks."""
    if x.shape!=y.shape:
        raise ValueError('paired tensors must have the same shape')
    b,n,d=x.shape
    key=slot_key(seed,n,d)
    root=smooth_root(n,'ma1')
    source=project(x,key,root)
    orders=embed(source)
    base=np.broadcast_to(np.arange(n),(b,n))
    for label,items,features in ((labels[0],x,source),(labels[1],y,project(y,key,root))):
        for attack,plan in attacks.items():
            if label==labels[1] and attack=='shuffle':
                continue
            if plan.keep.shape!=base.shape:
                raise ValueError('incorrect attack batch')
            if plan.keep.all():
                f=features
                inverse=base
            else:
                kept=base[plan.keep].reshape(b,-1)
                f=project(gather(items,kept),key,root)
                inverse=plan.keep.cumsum(axis=1)-1
            neg=gather(inverse,plan.apply(base))
            pos={name:gather(inverse,plan.apply(order)) for name,order in orders.items()}
            for perm in [neg,*pos.values()]:
                if not (np.sort(perm,axis=-1)==np.arange(perm.shape[1])).all():
                    raise ArithmeticError('dropped IDs differ across methods')
            original=score(f,dict.fromkeys(pos,neg),linear=linear)
            marked=score(f,pos,source.ok,linear=linear)
            name=label if attack=='none' else f'{label}_{attack}'
            yield name,{k:np.column_stack([original[k],marked[k]]) for k in original}
