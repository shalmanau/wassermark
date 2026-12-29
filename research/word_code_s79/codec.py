"""S79. One reading mode, one blind whole-text decision, no editor on read."""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import blake2b
from math import prod
from operator import index as integer
from random import Random

from wassermark.wordcode import words


LATIN = "abcdefghijklmnopqrstuvwxyz"
RUSSIAN = "абвгдеёжзийклмнопрстуфхцчшщъыьэюя"
KINDS = (("mark",), tuple(LATIN), tuple(RUSSIAN),
         tuple(x+y for x in LATIN for y in LATIN))
WEIGHTS = {"equal": (1,1,1,1), "short": (64,8,8,1)}
MODES = ("grid", "adaptive", "dense")
MIN_WORDS = 10
STEP = 5


class SearchLimit(ValueError):
    """Refuse the entire search without treating an incomplete result as optimal."""


@dataclass(frozen=True)
class Result:
    text: str
    edits: int
    path: tuple[int,...]
    words: int
    positions: tuple[int,...]      # zero-based active positions


@dataclass(frozen=True)
class Analysis:
    result: Result | None
    fractions: dict[int,int]      # numerator by response interval width
    modulus: int
    transitions: int
    cut: int


def rotate(x,d,p,mask):
    return ((x<<d)&mask) | (x>>(p-d))


def spread(bits,width,p):
    """Size of a union of equal cyclic intervals, one per attainable state."""
    if not bits:
        return 0
    mask=(1<<p)-1
    w=1
    while w<width:
        add=min(w,width-w)
        bits|=rotate(bits,add,p,mask)
        w+=add
    return bits.bit_count()


def assemble(rows,path):
    # The current editor includes separators in option.text. Older independent
    # sentences need an ordinary space at a boundary lacking any whitespace.
    out=[]
    for group,j in zip(rows,path,strict=True):
        s=group[j].text
        if out and not out[-1][-1].isspace() and not s[0].isspace():
            out.append(" ")
        out.append(s)
    return "".join(out)


def split(rows,mode):
    """Estimate join size, including possible phases and prefix lengths."""
    left=1
    right=prod(map(len,rows))
    best=None
    delta=0
    for i in range(len(rows)+1):
        possible=1 if i==0 else (delta+1)*(STEP if mode=="adaptive" else 1)
        item=(left+min(left,possible)*right,i)
        if best is None or item<best:
            best=item
        if i<len(rows):
            sizes=[len(v.seq) for v in rows[i]]
            delta+=max(sizes)-min(sizes)
            left*=len(rows[i])
            right//=len(rows[i])
    return best[1]


def validate(rows,budget):
    if not rows or len(rows)>128 or integer(budget)<0:
        raise ValueError("invalid rows or budget")
    for group in rows:
        if not group or len(group)>64:
            raise ValueError("empty or oversized group")
        for option in group:
            if (not option.seq or not isinstance(option.seq,tuple)
                    or tuple(words(option.text))!=option.seq or integer(option.edits)<0):
                raise ValueError("invalid option")
    if sum(max(len(v.seq) for v in group) for group in rows)>2000:
        raise ValueError("too many words")


def _number(seed,label,*args):
    data="\0".join(("S79-public",str(seed),label,*map(str,args)))
    return int.from_bytes(blake2b(data.encode(),digest_size=16).digest(),"big")


class Book:
    """Simulation of a fixed reader. The proof uses independent ideal shifts."""

    def __init__(self,seed,*,mode="grid",weights="equal",shift=None):
        if mode not in MODES or weights not in WEIGHTS:
            raise ValueError("unknown mode")
        self.seed,self.mode,self.weights=integer(seed),mode,weights
        self.ids=[]
        self.bands={}
        for group,width in zip(KINDS,WEIGHTS[weights]):
            for value in group:
                self.bands[value]=(len(self.ids),width)
                self.ids.extend([value]*width)
        self.p=100*len(self.ids)
        self.shift=Random(_number(seed,"shift",mode,weights)).randrange(self.p) \
            if shift is None else integer(shift)
        if not 0<=self.shift<self.p:
            raise ValueError("shift outside the ring")
        self.phase=_number(seed,"phase")%STEP
        self.first=0 if mode=="dense" else STEP-1+self.phase

    def _add(self,a,b):
        return (a+b)%self.p

    def _sub(self,a,b):
        return (a-b)%self.p

    def _targets(self,start,width):
        return tuple(self._sub(start+j,self.shift) for j in range(width))

    def _jump(self,i,w):
        if self.mode=="dense":
            return i+1
        if self.mode=="grid":
            return i+STEP
        block=(i-(STEP-1))//STEP
        return STEP-1+STEP*(block+1)+_number(self.seed,"next",i,w)%STEP

    def _score(self,i,w):
        return _number(self.seed,"position",i,w)%self.p

    def _length(self,n):
        return _number(self.seed,"length",n)%self.p

    def trace(self,seq):
        """Return pre-shift residue and the exact positions read."""
        i,z=self.first,self._length(len(seq))
        active=[]
        while i<len(seq):
            active.append(i)
            z=self._add(z,self._score(i,seq[i]))
            i=self._jump(i,seq[i])
        return z%self.p,tuple(active)

    def decode(self,seq):
        if len(seq)<MIN_WORDS:
            return None
        t=(self.trace(seq)[0]+self.shift)%self.p
        return self.ids[t] if t<len(self.ids) else None

    def read(self,text):
        return self.decode(words(text))

    def _extend(self,at,next_index,seq):
        i,z=next_index,0
        end=at+len(seq)
        while i<end:
            word=seq[i-at]
            z=self._add(z,self._score(i,word))
            i=self._jump(i,word)
        return end,i,z%self.p

    def analyze(self,rows,value,budget,*,coverage=True,max_work=1_000_000):
        """Cheapest legal write and exact shift coverage by interval width.

        For each exposed (prefix length, next read position), solve a separate
        suffix. This also handles variable-length rewrites. A failed quota does
        not trigger a retry with a different seed or reading method.
        """
        validate(rows,budget)
        start,width=self.bands[value]
        targets=self._targets(start,width)
        cut=split(rows,self.mode)
        work=0
        cache={}
        mask=(1<<self.p)-1 if coverage else 0
        reached=0
        best=None

        def extend(part,initial):
            nonlocal work
            layer={(initial[0],initial[1],0):(0,())}
            for group in part:
                new={}
                for (offset,slot,q),(cost,path) in layer.items():
                    work+=len(group)
                    if work>max_work:
                        raise SearchLimit("too many partial paths")
                    for j,v in enumerate(group):
                        price=cost+v.edits
                        if price>budget:
                            continue
                        address=(offset,slot,v.seq)
                        if address not in cache:
                            if len(cache)>=100_000:
                                raise SearchLimit("too many fragment transitions")
                            cache[address]=self._extend(*address)
                        n,i,z=cache[address]
                        tag=(n,i,self._add(q,z))
                        candidate=price,path+(j,)
                        if tag not in new or candidate<new[tag]:
                            new[tag]=candidate
                        if len(new)>90_000:
                            raise SearchLimit("too many boundary states")
                layer=new
            return layer

        fronts={}
        for (n,i,z),candidate in extend(rows[:cut],(0,self.first)).items():
            fronts.setdefault((n,i),{})[z]=candidate
        for address,front in fronts.items():
            back={}
            for (n,_,z),candidate in extend(rows[cut:],address).items():
                if n<MIN_WORDS:
                    continue
                tag=self._add(z,self._length(n))
                if tag not in back or candidate<back[tag]:
                    back[tag]=candidate
            if not back:
                continue
            if len(front)<=len(back):
                small,large,is_front=front,back,True
            else:
                small,large,is_front=back,front,False
            work+=len(small)*width
            if work>max_work:
                raise SearchLimit("too many joins")
            levels={}
            if coverage and reached!=mask:
                for z,(price,_) in large.items():
                    levels[price]=levels.get(price,0)|(1<<z)
                table={}
                acc=0
                for cost in sorted(levels):
                    acc|=levels[cost]
                    table[cost]=acc
                keys=tuple(sorted(table,reverse=True))
            for z,(price,path) in small.items():
                if coverage and reached!=mask:
                    lookup=next((x for x in keys if x<=budget-price),None)
                    if lookup is not None:
                        reached|=rotate(table[lookup],z,self.p,mask)
                for t in targets:
                    other=large.get(self._sub(t,z))
                    if other is None or price+other[0]>budget:
                        continue
                    full=path+other[1] if is_front else other[1]+path
                    candidate=price+other[0],full
                    if best is None or candidate<best:
                        best=candidate
        result=None
        if best is not None:
            price,path=best
            text=assemble(rows,path)
            seq=tuple(w for row,j in zip(rows,path,strict=True) for w in row[j].seq)
            if tuple(words(text))!=seq or self.read(text)!=value:
                raise ValueError("unstable rendering")
            _,active=self.trace(seq)
            result=Result(text,price,path,len(seq),active)
        counts=({w:spread(reached,w,self.p) for w in sorted(set(WEIGHTS[self.weights]))}
                if coverage else {})
        return Analysis(result,counts,self.p,work,cut)

    def write(self,rows,value,budget):
        return self.analyze(rows,value,budget,coverage=False).result

