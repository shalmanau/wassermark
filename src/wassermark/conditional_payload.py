"""S22h. Condition on shared low bits and read the complete S5-L message space.

The writer does not change.  Conditional on the common low-bit strata the
null distribution is a product of short polynomials.  No key-specific cutoff,
prompt, neural network or document ID is required.
"""
from __future__ import annotations

import heapq
import math
import operator

import numpy as np
from scipy.special import gammaincc

from .prose_payload import ProsePayload, select
from .score_powers import PowerLaw, _combine, _EPS, _MAX_WORK, _TRIM
from .walsh_clock import B, Q, PARITY, Decoding, fwht
from .walsh_local import cell
from .wordcode import MIN_WORDS, words


def weights(depth):
    """Integer midpoint scores for all (low stratum, high symbol) pairs."""
    d = operator.index(depth)
    if not 0<=d<=4:
        raise ValueError("use zero to four additional low bits")
    j = 1<<d
    return np.array([[math.floor(-16*math.log1p(-(k*j+l+.5)/(Q*j))) for k in range(Q)]
                     for l in range(j)],dtype=np.int64)


def tables(field,codes):
    if field.mirror:
        raise ValueError("the low bits must be shared, without reflection")
    raw = b"".join(field._material(code,0) for code in codes)
    x = np.frombuffer(raw,dtype="<u2").reshape(-1,10)
    integers = x[:,:4].copy().view("<u8").ravel()
    masks = x[:,4:4+B] & ((1<<field.bits)-1)
    return integers,masks


def events(reader,text):
    """Common marker, validated canonical addresses, and 8/16-bit writer cells."""
    terms = words(text)
    if len(terms)<MIN_WORDS:
        return None
    ids = reader.local.tok.encode(" ".join(terms),add_special_tokens=False).ids
    if not ids:
        raise ValueError("empty tokenization")
    addresses = reader.local.addresses(ids)
    if len(set(addresses))!=len(ids):
        raise ValueError("duplicate event address")
    sites = list(zip(addresses,ids,strict=True))
    s = -math.fsum(math.log1p(-reader.local.uniform(a,i)) for a,i in sites)
    marker = Decoding(0,float(gammaincc(len(ids),s)),1,len(ids),len(ids))
    return marker,sites,[cell(a,i) for a,i in sites]


def empty():
    return {b:Decoding(0,1.,1,0,0) for b in (0,8,16)}


class ConditionalLaw:
    """A positive sum law for fixed low strata. Only public kernels are cached."""

    def __init__(self,depth=2,*,cache_bytes=16*1024*1024):
        self.depth = operator.index(depth)
        self.w = weights(self.depth)
        self.groups = len(self.w)
        spectra = np.stack([fwht(row) for row in self.w])
        signs = 1-2*PARITY[np.arange(Q)[:,None]&np.arange(Q)[None,:]].astype(np.int64)
        self.signed = signs[None,:,:]*spectra[:,None,:]
        self.parts = [PowerLaw(row,max_cache_bytes=cache_bytes//self.groups) for row in self.w]

    def scores(self,integers,masks,bits):
        """One FWHT regardless of the number of strata, with exact integer scores."""
        n = len(integers)
        if (bits not in (8,16) or integers.shape!=(n,) or integers.dtype!=np.dtype("uint64")
            or masks.shape!=(n,B) or masks.dtype!=np.dtype("uint16")
            or (bits==8 and np.any(masks>=256))):
            raise ValueError("invalid event dimensions or masks")
        if n>np.iinfo(np.int64).max//(Q*Q*255):
            raise OverflowError("integer spectrum too large")
        hi = integers>>(64-B)
        lo = (integers>>(64-B-self.depth)) & (self.groups-1)
        addresses = np.zeros((n,Q),dtype=np.uint16)
        for i in range(B):
            half = 1<<i
            addresses[:,half:2*half] = addresses[:,:half] ^ masks[:,i,None]
        entries = np.zeros(1<<bits,dtype=np.int64)
        np.add.at(entries,addresses.ravel(),self.signed[lo,hi].ravel())
        hist = np.bincount(lo.astype(int),minlength=self.groups)
        return fwht(entries)//Q,hist

    def bounds(self,counts,s):
        """Outward enclosure. Rounding and trimming follow score_powers, also for mixed rows."""
        s = operator.index(s)
        cnt = tuple(map(operator.index,counts))
        if len(cnt)!=self.groups or min(cnt)<0:
            raise ValueError("invalid stratum counts")
        n = sum(cnt)
        if s<=sum(c*p._low for c,p in zip(cnt,self.parts,strict=True)):
            return 1.,1.
        if s>sum(c*p._high for c,p in zip(cnt,self.parts,strict=True)):
            return 0.,0.
        if n>_MAX_WORK//(16*256):
            raise OverflowError("count outside certified arithmetic range")
        active = [(i,v) for i,v in enumerate(cnt) if v]
        if len(active)==1:
            return self.parts[active[0][0]].bounds(n,s)
        heap = []
        for i,v in active:
            part = self.parts[i]
            with part._lock:
                row = part._row(v)
            heapq.heappush(heap,(len(row.mass),i,row))
        while len(heap)>1:
            _,i,x = heapq.heappop(heap)
            _,_,y = heapq.heappop(heap)
            z = _combine(x,y)
            heapq.heappush(heap,(len(z.mass),i,z))
        row = heap[0][2]
        k = s-row.start
        discarded = 5*(n-1)*_TRIM
        if k<=0:
            return max(0.,math.nextafter(1.-discarded,-math.inf)),1.
        if k>=len(row.suffix):
            return 0.,min(1.,discarded)
        p = float(row.suffix[k])
        if n<=10:
            return p,p
        depth = row.depth+len(row.mass)
        if depth>_MAX_WORK:
            raise OverflowError("tail outside certified arithmetic range")
        q = 1.-depth*_EPS
        lo = math.nextafter(q*p,-math.inf)
        hi = math.nextafter(p/q,math.inf)
        hi = math.nextafter(hi+discarded,math.inf)
        return max(0.,lo),min(1.,hi)

    def decode(self,field,codes):
        vals,hist = self.scores(*tables(field,codes),field.bits)
        i = int(vals.argmax())
        ties = int(np.count_nonzero(vals==vals[i]))
        p = self.bounds(hist,vals[i])[1]
        return Decoding(i,min(1.,len(vals)*p),ties,len(codes),len(codes))


class ConditionalReader:
    """Drop-in research alternative for S5-L0, with unchanged width-zero branch."""

    def __init__(self,tokenizer,key,*,law=None):
        self.prose = ProsePayload(tokenizer,key)
        self.law = ConditionalLaw() if law is None else law

    def candidates(self,text):
        prepared = events(self.prose,text)
        if prepared is None:
            return empty()
        marker,_,codes = prepared
        out = {0:marker}
        for b,field in self.prose.encoders.items():
            out[b] = self.law.decode(field,codes)
        return out

    def detect(self,text,*,alpha=.001):
        return select(self.candidates(text),alpha=alpha)
