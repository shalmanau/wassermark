"""S24. One protected whole-sentence change, receiver sees the final text only."""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache,reduce
import hashlib
from operator import xor

import numpy as np

from wassermark.sentence_bytes import _field
from wassermark.sentence_payload import segments
from .judge import BIT,widths


@dataclass(frozen=True)
class Hit:
    detected: bool
    value: int | None
    bits: int
    p: float
    reason: str


def _insert(basis,row):
    while row:
        pivot = row.bit_length()-1
        if pivot not in basis:
            basis[pivot] = row
            return True
        row ^= basis[pivot]
    return False


@lru_cache(maxsize=256)
def _columns(key,n,D):
    """First 10 independent rows are the GF(32) parity checks, then extend."""
    if not 2<=n<=32 or not 10<=D<=5*n:
        raise ValueError("infeasible matrix dimensions")
    mul,_ = _field(5)
    columns = [(1<<j) | (mul[i][1<<j]<<5) for i in range(n) for j in range(5)]
    basis = {}
    for bit in range(10):
        row = sum(((v>>bit)&1)<<i for i,v in enumerate(columns))
        if not _insert(basis,row):
            raise ArithmeticError("dependent header")
    # PCG64 is used for reproducible simulation. Calibration needs only the offset.
    digest = hashlib.blake2b(bytes([n]),key=key,digest_size=16,person=b"S24.rows").digest()
    rng = np.random.default_rng(int.from_bytes(digest,"little"))
    while len(basis)<D:
        row = int.from_bytes(rng.bytes((5*n+7)//8),"little") & ((1<<(5*n))-1)
        if _insert(basis,row):
            bit = len(basis)-1
            for i in range(5*n):
                columns[i] |= ((row>>i)&1)<<bit
    tables = []
    for i in range(n):
        vals = [0]
        for c in columns[5*i:5*i+5]:
            vals += [v^c for v in vals]
        tables.append(tuple(vals))
    return tuple(tables)


class Reader:
    """One alpha and one sentence definition must be selected before reading."""

    def __init__(self,key: bytes,alpha=.001,*,word_xor=False):
        if not isinstance(key,bytes) or len(key)!=44 or alpha not in (.001,.01):
            raise ValueError("expected 44 bytes and alpha .001 or .01")
        self.key = key[:32]
        self.offset = int.from_bytes(key[32:],"little")
        self.alpha = alpha
        self.word_xor = word_xor

    def symbol(self,i,tokens):
        if not 0<=i<32 or not tokens:
            raise ValueError("invalid sentence number or empty sentence")
        if self.word_xor:
            return reduce(xor,(hashlib.blake2b(w.encode(),key=self.key,digest_size=8,
                           person=b"S9.symbol").digest()[0] & 31 for w in tokens),0)
        data = bytes([i])+" ".join(tokens).encode()
        return hashlib.blake2b(data,key=self.key,digest_size=8,
                               person=b"S24.sentence").digest()[0] & 31

    def symbols(self,text):
        seq = segments(text)
        if not 1<=len(seq)<=32:
            return ()
        return tuple(self.symbol(i,s) for i,s in enumerate(seq))

    def active(self,n):
        if not 1<=n<=32:
            return {}
        return {b:d for b,d in widths(n,self.alpha).items() if d is not None}

    def tables(self,n):
        active = self.active(n)
        if not active:
            raise ValueError("no feasible width")
        return _columns(self.key,n,max(active.values()))

    def fee(self,n):
        return sum((1+31*n)*2.**(b-w) for b,w in self.active(n).items())

    def center(self,n,value=None,bits=0):
        w = self.active(n).get(bits)
        if type(bits) is not int or w is None:
            raise ValueError("no such width for this length")
        if bits==0:
            if value is not None:
                raise ValueError("use None for the unnumbered marker")
            value = 0
        if type(value) is not int or not 0<=value<1<<bits:
            raise ValueError("payload does not fit the requested width")
        state = (value<<2)|BIT.index(bits)
        return ((state<<10)^self.offset) & ((1<<w)-1),w

    def read(self,symbols):
        n = len(symbols)
        active = self.active(n)
        if not active:
            return Hit(False,None,0,1.,"length")
        if any(type(x) is not int or not 0<=x<32 for x in symbols):
            raise ValueError("invalid symbol")
        tables = self.tables(n)
        observed = reduce(xor,(table[x] for table,x in zip(tables,symbols,strict=True)),0)
        return self.correct(observed,n)

    def correct(self,observed,n):
        x = self.offset ^ observed
        if x&1023:
            delta = x&31
            if not delta:
                return Hit(False,None,0,1.,"infeasible_error")
            _,div = _field(5)
            i = div[delta][(x>>5)&31]
            if i>=n:
                return Hit(False,None,0,1.,"outside_positions")
            x ^= self.tables(n)[i][delta]
        b = BIT[(x>>10)&3]
        d = self.active(n).get(b)
        if d is None or ((x&((1<<d)-1))>>(12+b)):
            return Hit(False,None,0,1.,"outside")
        value = ((x>>12)&((1<<b)-1)) if b else None
        return Hit(True,value,b,self.fee(n),"payload" if b else "presence")

    def decode(self,text):
        return self.read(self.symbols(text))
