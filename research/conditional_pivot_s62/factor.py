"""S62 single-factor conditional scores. Scores use only externally fixed weights."""
from __future__ import annotations

from collections import Counter
import math

import numpy as np
from scipy.special import log_ndtr, ndtri

from wassermark.lexical_pivot import M,sample_key
from wassermark.word_tracks import cutoffs
from wassermark.wordcode import MIN_WORDS


LOG_UNIT=math.log(8./7.)
POINTS=np.asarray(cutoffs(3),dtype=np.int64)
H_MIN=.02
SAFETY=2.e-8


def whole(u):
    v=np.asarray(u,dtype=np.int64)
    if np.any((v<0)|(v>=M)):
        raise ValueError("u outside the 52-bit grid")
    return v


def base(u):
    return np.searchsorted(POINTS,u,side="right")


def fisher(z):
    return np.maximum(0,np.floor(-log_ndtr(-z)/LOG_UNIT-SAFETY)).astype(np.int32)


def location(linear,mu,h):
    return (linear/(1.+h)-mu)/h


def lower_shift(slo,hi_mu,min_h,max_h):
    """Minimum by interval arithmetic, without assuming independent endpoints."""
    numerator=np.minimum(slo/(1.+min_h),slo/(1.+max_h))-hi_mu
    return np.minimum(numerator/min_h,numerator/max_h)


class Factor:
    """One public language profile. No key or scores are used when fitting."""
    def __init__(self,weights):
        if not weights:
            raise ValueError("no groups")
        self.labels=tuple(sorted(weights))
        self.index={label:i for i,label in enumerate(self.labels)}
        b=np.array([weights[k] for k in self.labels],dtype=np.float64)
        if not np.all(np.isfinite(b)) or min(b)<=0:
            raise ValueError("weights must be finite and positive")
        self.b=b/np.linalg.norm(b)
        self.heavy=np.r_[0.,np.cumsum(np.sort(self.b**2)[::-1][:2])]
        if len(self.heavy)<3:
            self.heavy=np.r_[self.heavy,1.]

    def from_keys(self,keys):
        return self.from_functions([sample_key(k) for k in keys])

    def from_functions(self,getters):
        raw=np.array([[fn((x,(y,))) for fn in getters] for x,y in self.labels],dtype=np.int64)
        return Field(self,raw)


class Field:
    """One column per independently keyed experiment. Read probabilities round down."""
    def __init__(self,profile,raw):
        self.profile=profile
        self.raw=whole(raw)
        if self.raw.ndim!=2 or len(self.raw)!=len(profile.b) or self.raw.shape[1]==0:
            raise ValueError('incompatible table')
        self.size=self.raw.shape[1]
        self.valid=((self.raw>0)&(self.raw<M-1)).all(axis=0)
        data=np.clip(self.raw,1,M-2)
        self.lo=ndtri(data/M)
        self.hi=ndtri((data+1)/M)
        self.mu=profile.b@self.hi
        self.wg=self.lo*profile.b[:,None]
        self.w2=profile.b**2
        floor=np.sort(np.minimum(self.wg,0.),axis=0)[:2]
        self.penalty=np.vstack((np.zeros((1,self.size)),np.cumsum(floor,axis=0)))
        if len(self.penalty)<3:
            self.penalty=np.vstack((self.penalty,self.penalty[-1]))

    def score(self,indices,extra=0):
        """Conditional sum over known groups, lower bound with at most extra additions."""
        if not 0<=extra<=2:
            raise ValueError('addition budget')
        if not len(indices):
            return np.zeros(self.size,dtype=np.int32),True
        active=np.asarray(indices,dtype=int)
        h2=1.-float(self.w2[active].sum())
        # New groups can only come from the complement of the surviving set.
        lost=float(self.profile.heavy[extra])
        if extra and h2-lost<=H_MIN**2:
            available=self.w2.copy()
            available[active]=0.
            lost=float(np.sort(available)[-extra:].sum())
        if h2-lost<=H_MIN**2:
            return np.zeros(self.size,dtype=np.int32),False
        h=math.sqrt(h2)
        g=self.lo[active]
        center=self.wg[active].sum(axis=0)
        if extra:
            shift=lower_shift(center+self.penalty[extra],self.mu,math.sqrt(h2-lost),h)
        else:
            shift=location(center,self.mu,h)
        z=g+self.profile.b[active,None]*shift
        return fisher(z).sum(axis=0),True


def changes(terms,edges):
    if len(terms)!=len(edges)+1:
        raise ValueError("missing edge")
    # Tuple of edges to delete, optional known bridge, maximum unknown additions.
    yield "ins",(),None,1
    for i in range(len(terms)):
        if i:
            yield "ins",(edges[i-1],),None,2
        out=edges[max(0,i-1):i+1]
        yield "sub",out,None,len(out)
        bridge=(terms[i-1],edges[i][1]) if len(out)==2 else None
        yield "del",out,bridge,0


class Conditional:
    def __init__(self,field,lookup):
        self.field=field
        self.index=field.profile.index
        self.lookup=lookup

    def raw(self,edge):
        if edge in self.index:
            return self.field.raw[self.index[edge]]
        u=whole(self.lookup((edge[0],(edge[1],))))
        if u.shape!=(self.field.size,):
            raise ValueError("inconsistent keys")
        return u

    def evaluate(self,terms,edges):
        # Integer thresholds on n can be applied later. This retains the whole envelope.
        counts=Counter(edges)
        common=frozenset(self.index[e] for e in counts if e in self.index)
        ordinary={edge:base(self.raw(edge)) for edge in counts if edge not in self.index}
        unweighted=sum(ordinary.values(),np.zeros(self.field.size,dtype=np.int64))
        weighted={}
        def weight(known,extra):
            tag=(known,extra)
            if tag not in weighted:
                row,valid=self.field.score(sorted(known),extra)
                weighted[tag]=row if valid else None
            return weighted[tag]
        current=weight(common,0)
        n=len(counts)
        total=np.zeros_like(unweighted)
        if current is not None and len(terms)>=MIN_WORDS:
            total[self.field.valid]=(current+unweighted)[self.field.valid]
        output={name:{n:total} for name in ('clean','del','sub','ins')}
        if len(terms)<MIN_WORDS:
            return output
        for kind,gone,bridge,extra in changes(terms,edges):
            delta=Counter()
            delta.subtract(gone)
            if bridge is not None:
                delta[bridge]+=1
            q=n
            active=common
            rare=unweighted
            for edge,d in delta.items():
                was=counts[edge]>0
                present=counts[edge]+d>0
                if was==present:
                    continue
                q+=1 if present else -1
                if edge in self.index:
                    i=self.index[edge]
                    active=active|{i} if present else active-{i}
                else:
                    if edge not in ordinary:
                        ordinary[edge]=base(self.raw(edge))
                    rare=rare+ordinary[edge] if present else rare-ordinary[edge]
            existing=weight(active,extra)
            lower=np.zeros_like(unweighted) if existing is None else rare+existing
            if kind=='del' and len(terms)==MIN_WORDS:
                lower=np.zeros_like(unweighted)
            q+=extra
            old=output[kind]
            old[q]=np.minimum(old.get(q,lower),lower)
        return output

    def detect(self,edges):
        keep=set(edges)
        val,valid=self.field.score(sorted(self.index[g] for g in keep if g in self.index))
        if not valid or len(edges)+1<MIN_WORDS:
            return len(keep),np.zeros(self.field.size,dtype=np.int64)
        val=val.copy()
        for e in keep:
            if e not in self.index:
                val+=base(self.raw(e))
        return len(keep),np.where(self.field.valid,val,0)
