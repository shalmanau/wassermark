"""S24-F2. Exact error-count histograms for a common random shift on fixed texts."""
from __future__ import annotations

import argparse
from collections import defaultdict
from functools import reduce
from operator import xor
from pathlib import Path
import time

import numpy as np

from .channel import Reader
from .drafts import HERE, dump, load
from .evaluate import SEEDS, draw_key
from .fixed import NAMES, SHA, collect
from .judge import BIT

LENGTH = 38
SIZE = 1<<LENGTH


def observations(reader,rows):
    """Fixed observations without the common offset, grouped by length."""
    out = defaultdict(list)
    for symbols in rows:
        n = len(symbols)
        if reader.active(n):
            x = reduce(xor,(table[j] for table,j in zip(reader.tables(n),symbols,strict=True)),0)
            out[n].append(x)
    return {n: np.asarray(v,dtype=np.uint64) for n,v in out.items()}


def windows(reader,docs):
    """One count per document at most for each assignment of the low 12 bits."""
    if sum(map(len,docs.values()))>65535:
        raise ValueError("use at most 65,535 documents per histogram")
    f = np.zeros((4096,4,1024),dtype=np.uint16)
    same = defaultdict(list)
    for n,rows in docs.items():
        for b,w in reader.active(n).items():
            ell = w-12-b
            if not 0<=ell<=10:
                raise ValueError("unsupported high window")
            same[b,ell].append((n,rows))
    for (b,ell),group in same.items():
        j = BIT.index(b)
        mask = (1<<ell)-1
        hist = np.zeros(4096<<ell,dtype=np.int64)
        for n,rows in group:
            errors = np.array([0]+[v for t in reader.tables(n) for v in t[1:]],dtype=np.uint64)
            if np.unique(errors&1023).size!=len(errors):
                raise ArithmeticError("corrections share a low header")
            for offset in range(0,len(rows),512):
                val = rows[offset:offset+512,None]^errors[None,:]
                code = ((((val&4095)^(j<<10))<<ell)|((val>>(12+b))&mask))
                # add.at preserves repeated observations including full duplicates
                np.add.at(hist,code.ravel(),1)
        dst = f[:,j,:].reshape(4096,1024>>ell,1<<ell)
        dst += hist.reshape(4096,1,-1).astype(np.uint16)
    return f


def polys(a):
    """Histogram over last axis for each leading index, returned as coefficients."""
    k = int(a.max())+1
    flat = a.reshape(-1,a.shape[-1])
    idx = np.arange(len(flat),dtype=np.int64)[:,None]*k+flat
    h = np.bincount(idx.ravel(),minlength=len(flat)*k)
    return h.reshape(*a.shape[:-1],k)


def polynomial_chunk(f):
    """Sum over a chunk of 12-bit headers using the SHARED.md factorization."""
    count = f.shape[0]
    v = np.arange(64)[:,None]
    x = np.arange(256)
    left = f[:,0,x+256*(v%4)].astype(np.int32)
    left += f[:,1,x//16+16*v]
    a = polys(left)
    g = polys(f[:,3].reshape(count,256,4).transpose(0,2,1))
    # For each (u,h) sum A_{y mod 64} after translating by f_8(y).
    y = f[:,2].reshape(count,4,4,64)
    size = int(y.max())+a.shape[-1]
    codes = (np.arange(count*4).reshape(count,4,1,1)*size+y)[...,None]+np.arange(a.shape[-1])
    weights = np.broadcast_to(a[:,None,None,:,:],codes.shape)
    # np.bincount with weights sums in binary64. Each sum <= 256*256 exactly.
    b = np.bincount(codes.ravel(),weights.ravel(),minlength=count*4*size)
    b = b.reshape(count*4,size).astype(np.int64)
    if np.any(b.sum(axis=1)!=65536):
        raise ArithmeticError("lost a left window")
    # Integer outer products summed over (u,h). Coefficients are antidiagonals.
    g = g.reshape(count*4,-1)
    pairs = b.T@g
    result = np.zeros(sum(pairs.shape)-1,dtype=np.int64)
    i,j = np.nonzero(pairs)
    np.add.at(result,i+j,pairs[i,j])
    return result


def distribution(f):
    """Each header replicated 2**26 times, including invalid or unused high bits."""
    if f.ndim!=3 or f.shape[1:]!=(4,1024) or f.dtype!=np.uint16 or len(f)>4096:
        raise ValueError("expected at most 4096 four-window count profiles")
    if len(f)==0:
        return np.zeros(1,dtype=np.int64)
    max_size = int(f.max(axis=(0,2)).sum())+1
    hist = np.zeros(max_size,dtype=np.int64)
    high = f.max(axis=(1,2))
    hist[0] = int((high==0).sum())<<26
    # Group similar maximum counts to cap temporary polynomial degrees.
    for lo,hi,batch in ((1,8,64),(9,40,32),(41,256,8),(257,65535,1)):
        idx = np.flatnonzero((lo<=high)&(high<=hi))
        for start in range(0,len(idx),batch):
            block = polynomial_chunk(f[idx[start:start+batch]])
            hist[:len(block)] += block
    assert int(hist.sum())==len(f)<<26
    return np.trim_zeros(hist,"b")


def details(reader,docs):
    const = reader.alpha
    h = distribution(windows(reader,docs)).tolist()
    count = sum(map(len,docs.values()))
    mean_scaled = sum(len(v)*int(SIZE*reader.fee(n)) for n,v in docs.items())
    mean = mean_scaled/SIZE
    if sum(h)!=SIZE or sum(k*c for k,c in enumerate(h))!=mean_scaled:
        raise ArithmeticError("histogram normalization or expectation mismatch")
    indep = sum(len(v)*reader.fee(n)*(1-reader.fee(n)) for n,v in docs.items())
    var = sum(k*k*c for k,c in enumerate(h))/SIZE-mean**2
    observed = sum(reader.correct(int(x),n).detected for n,v in docs.items() for x in v)
    if observed>=len(h) or not h[observed]:
        raise ArithmeticError("observed count outside support")
    return dict(n=count,histogram=h,mean=mean,variance=var,independent=indep,
                hits=observed,upper_tail=sum(h[observed:])/SIZE,
                above_nominal=sum(h[int(count*const)+1:])/SIZE)


def check_short():
    """Exhaust common shifts through the actual reader at n=4, alpha=1%."""
    reader = Reader(draw_key(2027),.01)
    assert reader.active(4)=={0:16,4:20}
    rows = [(0,1,2,3),(0,1,2,3),(0,1,2,7),(0,1,4,7),(0,1,4,7),
            (5,1,4,7),(4,1,4,7),(19,5,11,14)]
    docs = observations(reader,rows)
    d = details(reader,docs)
    idx = np.arange(1<<20)
    accept = np.fromiter((reader.correct(int(i)^reader.offset,4).detected
                          for i in idx),dtype=np.uint8,count=len(idx))
    exact = np.bincount(sum(accept[idx^int(z)] for z in docs[4]))
    assert d["histogram"]==(exact<<18).tolist()
    return dict(states=len(idx),histogram=exact.tolist(),documents=len(rows))


def check_long():
    """Independent enumeration across all high bits of one artificial header."""
    rng = np.random.default_rng(624433)
    f = rng.integers(6,size=(1,4,1024),dtype=np.uint16)
    out = distribution(f).tolist()
    exact = np.zeros(21,dtype=np.int64)
    for j in range(0,1<<26,1<<18):
        x = j+np.arange(1<<18)
        count = sum(f[0,k,(x>>b)&1023] for k,b in enumerate(BIT))
        exact += np.bincount(count,minlength=21)
    assert out==np.trim_zeros(exact,"b").tolist()
    return dict(states=1<<26,histogram=out)


def cluster_demo():
    """256 distinct strings differing only in the first of twelve clauses."""
    r = Reader(draw_key(2027),.001)
    rows = []
    for i in range(256):
        name = "visitor"+chr(97+i//26)+chr(97+i%26)
        text = f"The first visitor was {name}. "+"The group walked together. "*11
        rows.append(r.symbols(text))
    assert all(len(t)==12 and t[1:]==rows[0][1:] for t in rows)
    d = details(r,observations(r,rows))
    assert len(d["histogram"])==257 and d["histogram"][-1]>=SIZE//16384
    d.update(p_all=d["histogram"][-1]/SIZE,distinct=len(set(rows)))
    return d


def run(path):
    start = time.process_time()
    checks = dict(short=check_short(),long=check_long(),template=cluster_demo())
    print("validated shifts",checks["template"]["p_all"],flush=True)
    control = load(HERE/"fixed.json")
    if control["sha"]!=SHA:
        raise ValueError("fixed corpus differs")
    rows,addr = collect(path)
    reports = []
    for seed in SEEDS:
        for alpha in (.001,.01):
            r = Reader(draw_key(seed),alpha)
            colors = [r.symbol(i,w) if i<32 else -1 for i,w in addr]
            for j,name in enumerate(NAMES):
                docs = observations(r,(tuple(colors[k] for k in row) for row in rows[j::4]))
                d = details(r,docs)
                prior = control["reports"][len(reports)]
                assert (prior["seed"],prior["alpha"],prior["group"])==(seed,alpha,name)
                assert all(d[k]==prior["groups"]["all"][k] for k in ("hits","n"))
                d.update(seed=seed,group=name,alpha=alpha)
                reports.append(d)
                print(seed,alpha,name,d["hits"],d["n"],round(d["variance"]/d["independent"],5),
                      round(d["above_nominal"],4),round(d["upper_tail"],4),flush=True)
    threshold = .05/24
    exceed = sum(row["upper_tail"]<threshold for row in reports)
    dump(HERE/"shared.json",dict(sha=SHA,checks=checks,reports=reports,threshold=threshold,
                                 exceed=exceed,cpu=time.process_time()-start))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("path",type=Path)
    run(**vars(p.parse_args()))
