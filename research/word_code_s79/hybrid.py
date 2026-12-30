"""S79-H. A direct product with a perfect low-bit Hamming layer."""

from collections import defaultdict
from dataclasses import replace
from operator import index as integer
from random import Random

from .codec import Book, MIN_WORDS, SearchLimit, STEP, WEIGHTS, _number
from .strict import Strict, center, syndrome


def _byte_catalog(b):
    b.bands={i:(i,1) for i in range(256)}
    b.ids=list(range(256))


def _shift(seed,tag,weights,p,shift):
    z=(Random(_number(seed,"hybrid-shift",tag,weights)).randrange(p)
       if shift is None else integer(shift))
    if not 0<=z<p:
        raise ValueError("outside product group")
    return z


class ByteBook(Book):
    """Known payload length, one uniform byte. No marker in this catalog."""
    def __init__(self,seed,*,mode,shift=None):
        # The inherited coverage code uses the same width 1 as 'equal'.
        super().__init__(seed,mode=mode,weights="equal")
        _byte_catalog(self)
        self.p=25600
        self.shift=_shift(self.seed,mode,"byte",self.p,shift)


class ByteStrict(Strict):
    def __init__(self,seed,*,shift=None):
        Book.__init__(self,seed,mode="dense",weights="equal")
        _byte_catalog(self)
        self.r=19
        self.p=1<<self.r
        self.centers=tuple(center(j,self.r) for j in self.ids)
        self.lookup=dict(zip(self.centers,self.ids,strict=True))
        self.shift=_shift(self.seed,"strict","byte",self.p,shift)


class Hybrid(Book):
    """Sensitive positions as G, one possible bit flip at each other word."""

    def __init__(self,seed,*,r=7,weights="equal",shift=None):
        if r not in (3,7):
            raise ValueError("choose 3 or 7")
        super().__init__(seed,mode="dense",weights="equal" if weights=="byte" else weights)
        if weights=="byte":
            _byte_catalog(self)
        self.r=r
        self.full=STEP-1+self.phase
        self.L=1<<r
        self.lowmask=self.L-1
        self.highmask=(1<<32)-self.L
        self.K=self.L//(r+1)
        self.centers=tuple(center(i,r) for i in range(self.K))
        self.lookup={c:i for i,c in enumerate(self.centers)}
        self.P,rem=divmod(100*len(self.ids),self.K)
        if rem:
            raise ValueError("nonintegral group size")
        self.p=self.P*self.L
        self.shift=_shift(self.seed,"H"+str(r),weights,self.p,shift)

    def _add(self,a,b):
        # This expression is also used on small NumPy uint32 arrays.
        return (((a&self.highmask)+(b&self.highmask))%self.p) | ((a^b)&self.lowmask)

    def _sub(self,a,b):
        return (((a&self.highmask)-(b&self.highmask))%self.p) | ((a^b)&self.lowmask)

    def sensitive(self,i):
        return i>=self.full and (i-self.full)%STEP==0

    def _score(self,i,w):
        if self.sensitive(i):
            return _number(self.seed,"full",i,w)%self.p
        return (_number(self.seed,"binary",i,w)&1)<<(i%self.r)

    def _targets(self,start,width):
        return tuple(self._sub((i//self.K)*self.L+self.centers[i%self.K],self.shift)
                     for i in range(start,start+width))

    def decode(self,seq):
        if len(seq)<MIN_WORDS:
            return None
        z=self._add(self.shift,self.trace(seq)[0])
        main,low=divmod(z,self.L)
        s=syndrome(low)
        if s:
            low^=1<<(s-1)
        j=main*self.K+self.lookup[low]
        return self.ids[j] if j<len(self.ids) else None

    def analyze(self,rows,value,budget,*,coverage=True,max_work=1_000_000):
        job=super().analyze(rows,value,budget,coverage=False,max_work=max_work)
        if not coverage:
            return job
        return replace(job,fractions=coverage_counts(self,rows,budget))


def states(b,rows,budget):
    """Auxiliary enumeration for low-cost measurements, not used to write."""
    import numpy as np
    layer={(0,0):np.array([0],dtype=np.uint32)}
    for group in rows:
        new=defaultdict(list)
        count=0
        fragments={}
        for (off,cost),states_ in layer.items():
            for option in group:
                price=cost+option.edits
                if price>budget:
                    continue
                count+=len(states_)
                if count>2_000_000:
                    raise SearchLimit("hybrid auxiliary enumeration cap")
                tag=off,option.seq
                if tag not in fragments:
                    fragments[tag]=b._extend(off,off,option.seq)
                n,_,z=fragments[tag]
                new[n,price].append(b._add(states_,z))
        layer={tag:np.concatenate(bucket) for tag,bucket in new.items()}
    reachable=np.zeros(b.p,dtype=np.bool_)
    for (n,_),states_ in layer.items():
        if n>=MIN_WORDS:
            reachable[b._add(states_,b._length(n))]=True
    return reachable.reshape(b.P,b.L)


def coverage_counts(b,rows,budget):
    """Exact union by factoring each aligned target into interval × subspace."""
    import numpy as np
    R=states(b,rows,budget)
    counts={}
    for width in sorted(set(WEIGHTS[b.weights])):
        k=min(b.K,width)
        # Within each coset of the k low centers all offsets must be tried.
        # Larger widths add consecutive whole cells in the cyclic first axis.
        hits=R.copy()
        for i in range(k.bit_length()-1):
            hits|=hits[:,np.arange(b.L)^b.centers[1<<i]]
        for j in range((width//k).bit_length()-1):
            hits|=np.roll(hits,1<<j,axis=0)
        counts[width]=int(hits.sum())
    return counts
