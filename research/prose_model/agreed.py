"""S56-M6. A pre-agreed format, deliberately *without* a presence test."""
from __future__ import annotations

from dataclasses import dataclass

from wassermark.wordcode import words
from .anchors import Reader
from .codec import SIZE
from .priced import lookup


ALPHABETS={"latin2":26**2,"bytes2":256**2}


def number(fmt,payload):
    if not isinstance(payload,bytes) or len(payload)!=2:
        raise ValueError("two bytes required")
    if fmt=="latin2" and all(97<=x<=122 for x in payload):
        return (payload[0]-97)*26+payload[1]-97
    if fmt=="bytes2":
        return int.from_bytes(payload,"big")
    raise ValueError("wrong format or payload")


def payload(fmt,n):
    if fmt not in ALPHABETS or not 0<=n<ALPHABETS[fmt]:
        raise ValueError("number out of range")
    if fmt=="latin2":
        a,b=divmod(n,26)
        return bytes((a+97,b+97))
    return n.to_bytes(2,"big")


def interval(fmt,value):
    q=ALPHABETS[fmt]
    i=number(fmt,value)
    return (i*SIZE+q-1)//q, ((i+1)*SIZE+q-1)//q


def dyadic(start,stop):
    """Integer interval as a disjoint cover by subtrees of the binary alphabet."""
    if not 0<=start<stop<=SIZE:
        raise ValueError("empty or invalid interval")
    while start<stop:
        left=(start&-start).bit_length() if start else SIZE.bit_length()
        width=min(left,(stop-start).bit_length())-1
        yield start>>width,width
        start+=1<<width


@dataclass(frozen=True)
class Agreed:
    key:bytes
    fmt:str

    def __post_init__(self):
        if self.fmt not in ALPHABETS or len(self.key)!=32:
            raise ValueError("one known format and 32-byte key are mandatory")

    def read(self,text):
        seq=words(text)
        if not seq:
            raise ValueError("no visible words")
        reader=Reader(self.key)
        h=reader.shift^reader.fragment(seq)
        return payload(self.fmt,h*ALPHABETS[self.fmt]//SIZE)

    def choose(self,rows,search,budget,cap,value):
        targets=list(dyadic(*interval(self.fmt,value)))
        choice=lookup(Reader(self.key),search,budget,targets)
        if choice is None or choice[0]>cap:
            return None
        score,edits,path=choice
        text=" ".join(row[j]["text"] for row,j in zip(rows,path,strict=True))
        if self.read(text)!=value:
            raise ArithmeticError("known-format verification failed")
        return dict(text=text,price=score,cost=edits,choices=path)


def enumerate_labels(reader,search,budget,cap):
    """Every feasible key-specific label in either agreed alphabet, for evaluation."""
    left,right=search
    labels={k:set() for k in ALPHABETS}
    for l,a in left.items():
        for r,b in right.items():
            joint=reader.crossing(l,r)^reader.shift
            for x,fee,d,_ in a:
                for y,cost,e,_ in b:
                    if d+e<=budget and fee+cost<=cap:
                        h=joint^x^y
                        for kind,M in ALPHABETS.items():
                            labels[kind].add(h*M//SIZE)
    return labels
