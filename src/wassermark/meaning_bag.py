"""Public unordered word-parity assay, with standard bchlib error correction."""
from functools import reduce
from hashlib import shake_128
from operator import xor
from typing import NamedTuple

from threading import local

from .meaning_frame import serialize,deserialize
from .meaning_select import Choice,capacity,select
from .meaning_text import Encoded,apply,words,valid_message,SEED

N=31
TRAIL=13
BITS=8*N


class Reading(NamedTuple):
    message:str
    flips:int


class Bag:
    def __init__(self,t=4,key=SEED):
        if t not in (2,4,6):raise ValueError('unsupported number of errors')
        import bchlib
        self.bch=bchlib.BCH(t,m=8)
        self.k=N-self.bch.ecc_bytes
        self.check=self.bch.ecc_bits
        assert self.check==self.bch.ecc_bytes*8
        self.salt=key+b'/unordered-bch/'+bytes([t])
        self.origin=self.hash(b'#')
        self.system=[self.col(i) for i in range(BITS)]

    def hash(self,b):
        return int.from_bytes(shake_128(self.salt+b).digest(N),'little')

    def bits(self,seq):
        # Repeated occurrences cancel within this call. Never cache user words.
        parity=set()
        for token in seq:
            if token in parity:
                parity.remove(token)
            else:
                parity.add(token)
        return reduce(xor,(1<<(self.hash(b'w'+s.encode())%BITS) for s in parity),0)

    def col(self,i):
        unit=(1<<i).to_bytes(N,'little')
        error=xor(int.from_bytes(self.bch.encode(unit[:self.k]),'little'),
                  int.from_bytes(unit[self.k:],'little'))
        return error | self.hash(b'p'+bytes([i]))<<self.check

    def project(self,x):
        result=0
        while x:
            bit=x&-x
            result ^= self.system[bit.bit_length()-1]
            x^=bit
        return result

    def raw(self,x):
        a=bytearray(x.to_bytes(N,'little'))
        data,ecc=a[:self.k],a[self.k:]
        count=self.bch.decode(data,recv_ecc=ecc)
        if count<0:return None
        self.bch.correct(data,ecc)
        if self.bch.encode(data)!=ecc:return None
        value=self.project(int.from_bytes(data+ecc,'little'))
        if value&((1<<(self.check+TRAIL))-1):return None
        msg=deserialize(value>>(self.check+TRAIL),BITS-TRAIL)
        if msg and valid_message(msg):return Reading(msg,count)
        return None

    def read(self,s):
        seq=words(s)
        if seq:return self.raw(self.origin^self.bits(seq))
        return None

    def problem(self,s,edits,mail):
        if not valid_message(mail):raise ValueError('bad message')
        value,n=serialize(mail)
        if n+TRAIL>self.k*8:raise ValueError('too long for profile')
        width=n+TRAIL+self.check
        mask=(1<<width)-1
        seq=words(s)
        before=self.project(self.origin^self.bits(seq))
        target=(before^(value<<(self.check+TRAIL)))&mask
        options=[]
        variants=[]
        for e in edits:
            change=self.bits(words(s[e.start:e.end]))^self.bits(words(e.text))
            d=self.project(change)&mask
            if d:
                options.append(Choice(e.start,e.end,d,e.cost))
                variants.append(e)
        return width,target,options,variants

    def write(self,s,edits,mail):
        width,target,options,variants=self.problem(s,edits,mail)
        limit=capacity(options)
        report=dict(width=width,options=len(options),bound=round(limit,3))
        if limit+5<width:return report,None
        pick=select(options,target,width)
        if not pick:return report,None
        selected=tuple(sorted((variants[i] for i in pick),key=lambda e:e.start))
        text=apply(s,selected)
        if self.read(text)!=Reading(mail,0):raise ArithmeticError('blind read failed')
        return report,Encoded(text,selected,True,width)


# Each decoder owns mutable error-correction state. A thread may handle
# many requests, but its reusable state never includes text or a result.
_runtime=local()


def codecs():
    if not hasattr(_runtime,'items'):
        try:
            _runtime.items=tuple(Bag(t) for t in (2,4,6))
        except ModuleNotFoundError as e:
            if e.name!='bchlib':raise
            _runtime.items=()
    return _runtime.items


def reconcile(previous, results):
    """Require agreement of all definite answers. Never promote a guess alone."""
    from .meaning_protocol import Conflict
    if isinstance(previous,Conflict):return previous
    definite=[r for r in results if r]
    if previous and not previous.tentative:
        definite.insert(0,previous)
    if not definite:return previous
    messages=tuple(dict.fromkeys(r.message for r in definite))
    if len(messages)>1:return Conflict(messages)
    return min(definite,key=lambda r:r.corrected)


def read(text):
    """Public studio reader, including previously verified transition records."""
    from .meaning_protocol import read as prior
    from .meaning_sparse import Found
    old=prior(text)
    modes=codecs()
    if not modes:return old
    seq=words(text)
    if not seq:return old
    matches=[]
    for codec in modes:
        result=codec.raw(codec.origin^codec.bits(seq))
        if result:
            matches.append(Found(result.message,'E'+str(codec.bch.t//2),bool(result.flips)))
    return reconcile(old,matches)
