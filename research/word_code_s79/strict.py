"""Mandatory one-word correction via a shortened binary Hamming code."""

from operator import index as integer
from random import Random

from .codec import Book, MIN_WORDS, _number


def syndrome(q):
    s=0
    while q:
        bit=q&(-q)
        s^=bit.bit_length()
        q^=bit
    return s


def center(j,r):
    """Put data in non-parity coordinates, set parity to cancel syndrome."""
    q=0
    for pos in range(1,r+1):
        if pos&(pos-1):
            q|=(j&1)<<(pos-1)
            j>>=1
    if j:
        raise ValueError("outside shortened Hamming code")
    s=syndrome(q)
    for i in range(s.bit_length()):
        if s&(1<<i):
            q|=1<<((1<<i)-1)
    return q


class Strict(Book):
    """Shift the entire binary word once. Reading accepts radius <=1."""

    def __init__(self,seed,*,weights="equal",shift=None):
        super().__init__(seed,mode="dense",weights=weights)
        self.r=21 if weights=="equal" else 22
        self.p=1<<self.r
        self.shift=Random(_number(seed,"strict-shift",weights)).randrange(self.p) \
            if shift is None else integer(shift)
        if not 0<=self.shift<self.p:
            raise ValueError("invalid binary shift")
        self.centers=tuple(center(j,self.r) for j in range(len(self.ids)))
        self.lookup=dict(zip(self.centers,self.ids,strict=True))
        assert len(self.lookup)==len(self.ids)

    @staticmethod
    def _add(a,b):
        return a^b

    _sub=_add

    def _score(self,i,w):
        return (_number(self.seed,"binary",i,w)&1)<<(i%self.r)

    def _targets(self,start,width):
        return tuple(t^self.shift for t in self.centers[start:start+width])

    def decode(self,seq):
        if len(seq)<MIN_WORDS:
            return None
        x=self.trace(seq)[0]^self.shift
        s=syndrome(x)
        if s>self.r:
            return None
        return self.lookup.get(x^(1<<(s-1)) if s else x)

    def analyze(self,rows,value,budget,*,coverage=False,max_work=1_000_000):
        if coverage:
            raise ValueError("cyclic coverage is undefined for XOR")
        return super().analyze(rows,value,budget,coverage=False,max_work=max_work)

