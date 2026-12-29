"""Research-only S56-M2 reader and minimum edit-distance matching."""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import blake2b

from wassermark.wordcode import words


DIM=27
SIZE=1<<DIM
OUTCOMES=1+256+65536
NOMINAL=OUTCOMES/SIZE
CAP=1<<18


def code(bits,value):
    if bits==0 and value is None:
        return 0
    if bits not in (8,16) or type(value) is not int or not 0<=value<1<<bits:
        raise ValueError("invalid width or value")
    return (1 if bits==8 else 257)+value


def unpack(symbol):
    if symbol==0:
        return 0,None
    if 1<=symbol<=256:
        return 8,symbol-1
    if 257<=symbol<OUTCOMES:
        return 16,symbol-257
    return None


@dataclass(frozen=True)
class Codec:
    key:bytes
    mode:str="pair"

    def __post_init__(self):
        if len(self.key)!=32 or self.mode not in ("pair","single"):
            raise ValueError("32-byte key and known profile required")

    @property
    def shift(self):
        return int.from_bytes(self.key[:4],"little")&(SIZE-1)

    def fragment(self,seq,previous=""):
        x=0
        for w in seq:
            token=w if self.mode=="single" else previous+" "+w
            h=blake2b(token.encode(),key=self.key[4:],digest_size=4,person=b"S56.M2.v1")
            x^=int.from_bytes(h.digest(),"little")&(SIZE-1)
            previous=w
        return x

    def detect(self,text):
        core=words(text)
        return unpack(self.shift^self.fragment(core)) if core else None


def counts(rows,budget):
    """Strings under the sum of sentence-edit costs, before syndrome collisions."""
    by_cost=[1]+[0]*budget
    for row in rows:
        layer=[0]*(budget+1)
        for option in row:
            d=option["cost"]
            for j in range(budget+1-d):
                layer[d+j]+=by_cost[j]
        by_cost=layer
    return sum(by_cost)


def features(codec,rows):
    previous=""
    out=[]
    for row in rows:
        base=words(row[0]["text"])
        if not base:
            raise ValueError("empty anchor")
        labels=[]
        for i,v in enumerate(row):
            seq=words(v["text"])
            if not seq or seq[-1]!=base[-1]:
                raise ValueError("changed final anchor")
            loss=v.get("excess") or 0.
            labels.append((codec.fragment(seq,previous),v["cost"],loss,i))
        previous=base[-1]
        out.append(labels)
    return out


def _prefixes(rows,indices,budget):
    data={0:(0,0.,())}
    trimmed=0
    for i in indices:
        nxt={}
        for mask,(dist,quality,path) in data.items():
            for delta,c,q,j in rows[i]:
                if dist+c>budget:
                    continue
                value,rank=mask^delta,(dist+c,quality+q,path+(j,))
                if value not in nxt or rank<nxt[value]:
                    nxt[value]=rank
        if len(nxt)>CAP:
            trimmed+=len(nxt)-CAP
            nxt=dict(sorted(nxt.items(),key=lambda item:item[1])[:CAP])
        data=nxt
    return data,trimmed


def prepare(codec,rows,budget):
    encoded=features(codec,rows)
    sides=[[],[]]
    sizes=[1,1]
    for i in sorted(range(len(rows)),key=lambda i:-len(rows[i])):
        j=int(sizes[0]>sizes[1])
        sides[j].append(i)
        sizes[j]*=len(rows[i])
    (a,c1),(b,c2)=(_prefixes(encoded,s,budget) for s in sides)
    return a,b,sides,c1+c2


def match(codec,rows,search,budget,bits,value):
    a,b,sides,_=search
    target=codec.shift^code(bits,value)
    best=None
    for x,(d,q,p) in a.items():
        other=b.get(x^target)
        if other is None or d+other[0]>budget:
            continue
        ordering=(d+other[0],q+other[1],p,other[2])
        if best is None or ordering<best:
            best=ordering
    if best is None:
        return None
    ids=[0]*len(rows)
    for indices,path in zip(sides,best[2:],strict=True):
        for slot,col in zip(indices,path,strict=True):
            ids[slot]=col
    output=" ".join(row[j]["text"] for row,j in zip(rows,ids,strict=True))
    if codec.detect(output)!=(bits,value):
        raise ArithmeticError("independent read failed")
    return {"text":output,"choices":ids,"distance":best[0],"model_cost":best[1]}
