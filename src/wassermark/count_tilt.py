"""Finite-frequency watermark tilting with an optional future-count forecast."""
from __future__ import annotations

from collections import Counter
import math
import numpy as np

from .projected_race import weighted_choice


def poisson_mean(rate, last=8):
    """Truncated Poisson probabilities for 0..last, excluding the tail."""
    q=math.exp(-rate)
    yield q
    for k in range(1,last+1):
        q*=rate/k
        yield q


def base_distributions(steps, last=8):
    """Offline-only oracle forecast along frozen, independent future choices."""
    pmf={}
    forecasts=[]
    empty=(1.,)+(0.,)*last
    for step in reversed(steps):
        forecasts.append({c:pmf.get(c,empty) for c in step})
        for c,p in step.items():
            f=pmf.get(c,empty)
            pmf[c]=((1-p)*f[0],)+tuple((1-p)*f[k]+p*f[k-1] for k in range(1,last+1))
    return forecasts[::-1]


def tilt(p,h,maximum=2.5,kl_limit=.2):
    if maximum<0 or kl_limit is not None and kl_limit<0:
        raise ValueError('negative budget')

    def at(lam):
        e=np.exp(lam*h)
        z=float(p@e)
        factor=e/z
        kl=lam*float((p*factor)@h)-math.log(z)
        return factor,max(0.,kl)

    f,kl=at(maximum)
    if kl_limit is None or kl<=kl_limit:
        return f,kl,maximum
    left,right=0.,maximum
    for _ in range(18):
        mid=(left+right)*.5
        if at(mid)[1]>kl_limit:
            right=mid
        else:
            left=mid
    f,kl=at(left)
    return f,kl,left


class Step:
    """Map ordinary candidate probabilities into visible groups plus a fixed rest."""
    def __init__(self,classes,p,ids):
        p=np.array(p,dtype=float)
        if p.ndim!=1 or len(p)!=len(ids) or not np.isfinite(p).all() or p.min(initial=0.)<0 or not p.sum()>0:
            raise ValueError('bad candidate probabilities')
        self.p=p/p.sum()
        self.ids=ids
        self.labels=[classes.code(int(i)) for i in ids]
        sums=Counter()
        for c,v in zip(self.labels,self.p,strict=True):
            if c and v>0:
                sums[c]+=float(v)
        self.mass=sums
        self.active=list(sums)
        self.visible=sum(sums.values())
        lookup={c:i for i,c in enumerate(sums)}
        self.indices=np.array([lookup.get(c,-1) for c in self.labels])
        if sums:
            self.conditional=np.array(list(sums.values()))/self.visible


class TiltSampler:
    """Counts change only on observed classes. Each answer has its own sampler."""
    METHODS=('forecast','next','zero','oracle','fixed')
    def __init__(self,reader,rng,frequencies,*,method='forecast'):
        if method not in self.METHODS:
            raise ValueError('bad forecast')
        self.reader=reader
        self.rng=rng
        self.method=method
        self.frequencies=frequencies
        self.counts=Counter()
        self.written=0
        self.tape={}

    def value(self,c,forecast):
        i=self.counts[c]
        v=self.tape.setdefault(c,[])
        if self.method in ('forecast','zero'):
            mu=max(12.,64.-.65*self.written)*self.frequencies.get(c,0.)
            f=(math.exp(-mu),) if self.method=='zero' else tuple(poisson_mean(mu)) if mu else (1.,)
        elif self.method=='oracle':
            if forecast is None:
                raise ValueError('missing future distribution')
            f=forecast[c]
        else:
            f=(1.,)
        # Truncate exact zeros only; the missing tail has centered expectation zero.
        end=len(f)
        while end and f[end-1]==0.:
            end-=1
        for j in range(len(v),i+end):
            v.append(self.reader.indicator(c,j)-self.reader.rate)
        return sum(f[k]*v[i+k] for k in range(end))

    def probabilities(self,step,forecast=None):
        if len(step.active)<2:
            return step.p,0.,0.
        h=np.array([self.value(c,forecast) for c in step.active])
        options=(2.,None) if self.method=='fixed' else (2.5,.20)
        multiplier,kl,lam=tilt(step.conditional,h,*options)
        w=np.append(multiplier,1.)
        adjusted=step.p*w[step.indices]
        return adjusted,kl*step.visible,lam

    def choose(self,step,p):
        i=weighted_choice(p,self.rng)
        c=step.labels[i]
        if c:
            self.written+=1
            self.counts[c]+=1
        return int(step.ids[i])

    def draw(self,probability,ids):
        step=Step(self.reader.classes,probability,ids)
        p,_,_=self.probabilities(step)
        return self.choose(step,p)
