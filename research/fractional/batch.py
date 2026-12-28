"""Batched interpolation. The scalar implementation is the reference."""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy.optimize import linear_sum_assignment

from wassermark.assignment import slot_key
from wassermark.fractional import position_map, represent
from research.assignment.batch import SKIP, gather, normalized

SPECS={
    'U_linear6':('U','linear',6,True),
    'U_step6':('U','step',6,True),
    'R_linear6':('R','linear',6,True),
    'R_step6':('R','step',6,True),
    'left6':('R','left',6,False),
    'left3':('R','left',3,False),
}


@dataclass
class Inputs:
    projections: dict
    valid: dict
    gram: np.ndarray


def project(batch,key):
    """Reuse Gram matrices, falling back to SVD in the rank boundary zone."""
    x,good=normalized(batch)
    b,n,d=x.shape
    if not 2<=n<=d or key.shape!=(6,d) or not np.isfinite(key).all():
        raise ValueError('bad input for H8c')
    gram=x@x.swapaxes(1,2)
    raw=x@key.T
    eigen,vectors=np.linalg.eigh(gram)
    floor=(np.finfo(float).eps*max(n,d)*np.sqrt(n))**2
    well=eigen[:,0]>np.maximum(floor*16,eigen[:,-1]*1.e-8)
    scales=np.sqrt(np.where(well[:,None],eigen,1.))
    polar=(vectors/scales[:,None,:])@(vectors.swapaxes(1,2)@raw)
    full=well&good
    for i in np.flatnonzero(good&~well):
        u=represent(batch[i],'U')
        if u is not None:
            polar[i]=u@key.T
            full[i]=True
    return Inputs({'U':polar,'R':raw},{'U':full,'R':good},gram)


@lru_cache(maxsize=96)
def positions(n,shape,k,center):
    h=position_map(n,k,shape)
    if center:
        h-=h.mean(axis=0)
    h.setflags(write=False)
    return h


def statistic(data,order,spec):
    geo,shape,k,center=spec
    b,m=order.shape
    h=positions(m,shape,k,center)
    # Unpermute position coefficients so that we can reuse the raw Gram.
    w=h[order.argsort(axis=1)]
    numerator=np.einsum('bmk,bmk->b',w,data.projections[geo][:,:,:k])
    if geo=='U':
        scale=np.full(b,np.linalg.norm(h))
    else:
        variance=np.einsum('bmk,bmk->b',w,data.gram@w)
        scale=np.sqrt(np.maximum(0.,variance))
        # Near zero, subtraction in the Gram destroys accuracy. Callers
        # replace these rare values from raw rows via direct evaluation.
    return numerator,scale


def read(data,order,spec,original,key):
    from wassermark.fractional import read_rows
    geo,shape,k,center=spec
    top,bottom=statistic(data,order,spec)
    keep=data.valid[geo]&(bottom>1.e-12)
    z=np.where(keep,top/np.where(keep,bottom,1.),SKIP)
    if geo=='R':
        for i in np.flatnonzero(data.valid[geo]&(bottom<1.e-5)):
            rows=represent(original[i,order[i]],geo)
            direct=read_rows(rows,key[:k],shape,center=center)
            z[i]=SKIP if direct is None else direct
    return z


def place(data,original,key):
    b,n=original.shape[:2]
    base=np.arange(n)
    out={}
    for name,spec in SPECS.items():
        geo,shape,k,_=spec
        h=positions(n,shape,k,False)
        scores=data.projections[geo][:,:,:k]@h.T
        order=np.empty((b,n),dtype=int)
        for i,s in enumerate(scores):
            rows,cols=linear_sum_assignment(s,maximize=True)
            order[i,cols]=rows
        if shape!='linear':
            cuts=np.where((h[:-1]!=h[1:]).any(axis=1))[0]+1
            for group in np.split(order,cuts,axis=1):
                group.sort(axis=1)
        if not (np.sort(order,axis=1)==base).all():
            raise AssertionError('not a permutation')
        ok=read(data,order,spec,original,key)!=SKIP
        order[~ok]=base
        out[name]=(order,ok)
    return out


def evaluate_batch(x,y,seed,attacks,*,labels=('en','trans')):
    """Same input IDs and edit coordinates as research.assignment.batch."""
    if x.shape!=y.shape:
        raise ValueError('need aligned arrays')
    b,n,d=x.shape
    key=slot_key(seed,6,d)
    f=project(x,key)
    orders=place(f,x,key)
    base=np.broadcast_to(np.arange(n),(b,n))
    for label,items,features in ((labels[0],x,f),(labels[1],y,project(y,key))):
        for attack,plan in attacks.items():
            if label==labels[1] and attack=='shuffle':
                continue
            if plan.keep.shape!=base.shape:
                raise ValueError('invalid mask')
            if plan.keep.all():
                a,data,inverse=items,features,base
            else:
                ids=base[plan.keep].reshape(b,-1)
                a=gather(items,ids)
                data=project(a,key)
                inverse=plan.keep.cumsum(axis=1)-1
            neg=gather(inverse,plan.apply(base))
            methods={}
            for name,(order,ok) in orders.items():
                pos=gather(inverse,plan.apply(order))
                if not (np.sort(pos,axis=1)==np.arange(pos.shape[1])).all():
                    raise AssertionError('invalid retained order')
                unmarked=read(data,neg,SPECS[name],a,key)
                marked=read(data,pos,SPECS[name],a,key)
                methods[name]=np.column_stack([unmarked,np.where(ok,marked,SKIP)])
            condition=label if attack=='none' else f'{label}_{attack}'
            yield condition,methods
