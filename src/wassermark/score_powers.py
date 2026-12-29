"""Conservative tails of a sum of iid scores on 32 equally likely symbols.

The public fast path uses only positive convolutions and dot products. The
last convolution is never materialised. See research/score_powers/THEORY.md
for the rounding model, lost-mass bound and certification of cutoffs.
"""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
import math
import operator
import threading

import numpy as np


_TRIM = 2.0**-100
_FLOOR = 2.0**-480
_EPS = 2.0**-52
_BLOCK = 4096
_MAX_WORK = 1 << 51


@dataclass(frozen=True, slots=True)
class _Row:
    start: int
    mass: np.ndarray
    suffix: np.ndarray
    depth: int

    @property
    def size(self):
        return self.mass.nbytes+self.suffix.nbytes


def _direct(x, y):
    """Bound the inner product length used by NumPy even on large texts."""
    if len(x)<len(y):
        x,y = y,x
    if len(y)<=_BLOCK:
        return np.convolve(x,y)
    result = np.zeros(len(x)+len(y)-1)
    for offset in range(0,len(y),_BLOCK):
        part = np.convolve(x,y[offset:offset+_BLOCK])
        result[offset:offset+len(part)] += part
    return result


def _combine(a: _Row, b: _Row):
    depth = a.depth+b.depth+4*min(len(a.mass),len(b.mass))
    mass = _direct(a.mass,b.mass)
    if depth+len(mass)>_MAX_WORK:
        raise OverflowError('too many operations to certify the distribution')
    # Every retained nonzero product at the next node is >= 2^-960.
    mass[mass<_FLOOR] = 0.
    left = int(np.searchsorted(mass.cumsum(),_TRIM,side='right'))
    right = len(mass)-int(np.searchsorted(mass[::-1].cumsum(),_TRIM,side='right'))
    if right<=left:
        raise ArithmeticError('trimming removed the complete distribution')
    p = mass[left:right].copy()
    return _Row(a.start+b.start+left,p,p[::-1].cumsum()[::-1],depth)


def _joint_sf(a: _Row,b: _Row,k: int):
    """Retained upper tail at offset k from the first stored pair of scores."""
    start = max(0,k+1-len(b.mass))
    stop = min(k,len(a.mass))
    # For 0<k-i<len(b), multiply by the corresponding partial suffix.
    partial = 0.
    if start<stop:
        partial = float(np.sum(a.mass[start:stop]*b.suffix[k-stop+1:k-start+1][::-1]))
    # For i>=k, all retained values of b qualify.
    if k<len(a.mass):
        partial += float(a.suffix[k])*float(b.suffix[0])
    return partial


class PowerLaw:
    """One reader per public integer score table. No text or keys are cached."""

    def __init__(self, weights, *, max_cache_bytes=16*1024*1024):
        values = np.asarray(weights)
        if (values.shape!=(32,) or values.dtype.kind not in 'iu' or
                values.min()<0 or values.max()>255):
            raise ValueError('32 integer scores from 0 to 255 required')
        self._low = int(values.min())
        self._high = int(values.max())
        p = np.bincount(values.astype(int)-self._low).astype(np.float64)/32.
        self._one = _Row(self._low,p,p[::-1].cumsum()[::-1],0)
        self._capacity = operator.index(max_cache_bytes)
        if self._capacity<0:
            raise ValueError('negative cache budget')
        self._lock = threading.RLock()
        self._cache = OrderedDict()
        self._used = 0
        self._hits = self._misses = 0

    def clear(self):
        with self._lock:
            self._cache.clear()
            self._used = self._hits = self._misses = 0

    def cache_info(self):
        """Number of cached powers and bytes occupied by their two arrays."""
        with self._lock:
            return dict(rows=len(self._cache),bytes=self._used,limit=self._capacity,
                        hits=self._hits,misses=self._misses)

    def _row(self,n):
        if n==1:
            return self._one
        existing = self._cache.get(n)
        if existing is not None:
            self._hits += 1
            self._cache.move_to_end(n)
            return existing
        self._misses += 1
        if n%2==0:
            x = self._row(n//2)
            result = _combine(x,x)
        else:
            result = _combine(self._row(n-1),self._one)
        if result.size<=self._capacity:
            while self._used+result.size>self._capacity:
                _,old = self._cache.popitem(last=False)
                self._used -= old.size
            self._cache[n] = result
            self._used += result.size
        return result

    def bounds(self,n,s):
        """Outward enclosure of P(S_n >= s), including the probability at s."""
        n,s = operator.index(n),operator.index(s)
        if n<0:
            raise ValueError('negative count')
        if s<=n*self._low:
            return 1.,1.
        if s>n*self._high:
            return 0.,0.
        if n==1:
            p = float(self._one.suffix[s-self._low])
            return p,p
        # The bound also keeps subsequent integer factors exactly representable.
        if n>_MAX_WORK//(16*(self._high-self._low+1)):
            raise OverflowError('count outside certified arithmetic range')
        with self._lock:
            a = self._row(n//2)
            b = a if n%2==0 else self._row(n//2+1)
        k = s-a.start-b.start
        discarded = 5*(n-1)*_TRIM
        if k<=0:
            return max(0.,math.nextafter(1.-discarded,-math.inf)),1.
        if k>=len(a.mass)+len(b.mass)-1:
            return 0.,min(1.,discarded)
        p = _joint_sf(a,b,k)
        if n<=10:
            # All numerators fit 50 bits. No tiny mass has been discarded.
            return p,p
        depth = a.depth+b.depth+len(a.mass)+len(b.mass)+2*min(len(a.mass),len(b.mass))+4
        if depth>_MAX_WORK:
            raise OverflowError('tail outside certified arithmetic range')
        q = 1.-depth*_EPS
        lo = math.nextafter(q*p,-math.inf)
        hi = math.nextafter(p/q,math.inf)
        hi = math.nextafter(hi+discarded,math.inf)
        return max(0.,lo),min(1.,hi)

    def sf(self,n,s):
        """Conservative upper bound, compatible with ScoreLaw.sf(n,s)."""
        return self.bounds(n,s)[1]

    def critical(self,n,alpha):
        """Least score with a certified upper tail <= alpha, or max_score+1."""
        n = operator.index(n)
        if n<0 or not 0<=alpha<1:
            raise ValueError('nonnegative count and 0 <= alpha < 1 required')
        # If the total uncertainty from the omitted mass already exceeds
        # alpha, no stored score can meet the conservative test.
        if n>10 and alpha<5*(n-1)*_TRIM:
            return n*self._high+1
        lo,hi = n*self._low,n*self._high+1
        while hi-lo>1:
            mid = (lo+hi)//2
            if self.sf(n,mid)<=alpha:
                hi = mid
            else:
                lo = mid
        # The true survival function is monotone. A rounded endpoint may
        # fluctuate on a plateau. Stop only when all earlier scores are
        # provably above alpha, also for degenerate score alphabets.
        while lo>n*self._low:
            lower,upper = self.bounds(n,lo)
            if lower>alpha:
                break
            if upper<=alpha:
                hi = lo
            lo -= 1
        return hi
