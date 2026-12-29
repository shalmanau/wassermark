"""S22g. Revisit 1/4 likely integers with selected and optional competing uniforms.

Primary S22h is in wassermark.conditional_payload.  Reading shared jitter
directly is a comparison only: H0 for a fixed text holds by union bound but
a wrong number from actively generated text no longer has the same null.
"""
from __future__ import annotations

import hashlib
import math

import numpy as np
from scipy.special import gammaincc

from wassermark.competitor_rank import shrink, values
from wassermark.conditional_payload import empty, events, tables
from wassermark.prose_payload import ProsePayload, select
from wassermark.walsh_clock import B, Decoding, PARITY, scores
from wassermark.walsh_local import cell

LOW_MASK = (1 << (52-B))-1


def uniform_matrix(raw,masks,messages):
    """The same 52-bit midpoints as WalshClock.uniform, for each shortlisted number."""
    labels = PARITY[(masks[None,:,:] & messages[:,None,None]).astype(np.uint16)]
    low = (raw>>12)&LOW_MASK
    shift = np.bitwise_or.reduce(labels.astype(np.uint64) << np.arange(B,dtype=np.uint64),axis=2)
    high = (raw>>(64-B)) ^ shift
    return (((high<<(52-B))|low).astype(np.float64)+.5)*2.**-52


def shortlist(values,k):
    if k==1:
        return np.array([int(np.argmax(values))],dtype=np.uint16)
    cut = np.partition(values,len(values)-k)[-k]
    above = np.flatnonzero(values>cut)
    ties = np.flatnonzero(values==cut)
    return np.concatenate([above,ties[:k-len(above)]]).astype(np.uint16)


def competitors(field,sites,h,candidates):
    if len(h)!=len(sites):
        raise ValueError("one prediction per site expected")
    codes,weights,starts,where = [],[],[],[]
    for k,((address,observed),shares) in enumerate(zip(sites,h,strict=True)):
        if not shares:
            continue
        if (observed in shares or not math.isclose(math.fsum(shares.values()),1.,rel_tol=1.e-10)
            or any(not v>0. for v in shares.values())):
            raise ValueError("exclude the observed class and normalize competitors")
        starts.append(len(codes))
        where.append(k)
        for i,v in shares.items():
            codes.append(cell(address,i))
            weights.append(v)
    a = np.full((len(candidates),len(h)),np.nan)
    if starts:
        raw,masks = tables(field,codes)
        clocks = -np.log(uniform_matrix(raw,masks,candidates))/np.asarray(weights)
        a[:,where] = np.minimum.reduceat(clocks,starts,axis=1)
    return a


def rescore(field,codes,sites,k,mode,h):
    raw,masks = tables(field,codes)
    base = scores(raw>>(64-B),masks,field.bits)
    leaders = shortlist(base,k)
    if mode=="redraw":
        # Separate random tape unnecessary for the included true width if the goal is H0 only.
        # This control restores conditional validity at a wrong number under the ideal model.
        material = b"".join(hashlib.blake2b(c,key=field._key,person=b"S22g.repeat"+bytes([field.bits]),
                                           digest_size=8).digest() for c in codes)
        redraw = np.frombuffer(material,dtype="<u8")
        raw = ((raw>>(64-B))<<(64-B))|(redraw&((1<<(64-B))-1))
    u = uniform_matrix(raw,masks,leaders)
    if mode in ("full","redraw"):
        contributions = -np.log1p(-u)
    else:
        a = competitors(field,sites,h,leaders)
        e = -np.log(u)
        contributions = values(e,a) if mode=="rank" else shrink(e,a)
    sums = np.array([math.fsum(row) for row in contributions])
    j = int(sums.argmax())
    tied = int(np.count_nonzero(sums==sums[j]))
    n = len(sites)
    return Decoding(int(leaders[j]),min(1.,(1<<field.bits)*float(gammaincc(n,sums[j]))),tied,n,n)


class ShortlistReader:
    def __init__(self,tok,key,*,k,mode):
        if k not in (1,4) or mode not in ("full","redraw","rank","shrink"):
            raise ValueError("outside declared sweep")
        self.prose = ProsePayload(tok,key)
        self.k,self.mode = k,mode

    def candidates(self,text,alternatives=None):
        prepared = events(self.prose,text)
        if prepared is None:
            return empty()
        marker,sites,codes = prepared
        answer = {0:marker}
        if self.mode in ("rank","shrink") and alternatives is None:
            raise ValueError("missing public forecasts")
        for b,field in self.prose.encoders.items():
            answer[b] = rescore(field,codes,sites,self.k,self.mode,alternatives)
        return answer

    def detect(self,text,*,alpha=.001,alternatives=None):
        return select(self.candidates(text,alternatives),alpha=alpha)
