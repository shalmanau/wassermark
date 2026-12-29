"""S56-M3. Two exact crossing words at the boundary of the search halves."""
from __future__ import annotations

from dataclasses import dataclass
from math import prod

from wassermark.wordcode import words
from .codec import CAP, OUTCOMES, SIZE, Codec, code, unpack

REPLICAS=64
TOTAL=OUTCOMES+REPLICAS*26**2


def symbols(bits,value):
    ids=[code(bits,value)]
    if bits==16:
        a,b=divmod(value,256)
        if 97<=a<=122 and 97<=b<=122:
            base=OUTCOMES+REPLICAS*(26*(a-97)+b-97)
            ids.extend(range(base,base+REPLICAS))
    return ids


def decode(s):
    if OUTCOMES<=s<TOTAL:
        i,j=divmod((s-OUTCOMES)//REPLICAS,26)
        return 16,256*(97+i)+97+j
    return unpack(s)


@dataclass(frozen=True)
class Reader(Codec):
    """Scan raw text once. No syntax parser, variant table or segmentation needed."""
    def detect(self,text):
        seq=words(text)
        return decode(self.shift^self.fragment(seq)) if seq else None

    def crossing(self,left,right):
        return 0 if self.mode=="single" else self.fragment([right],left)^self.fragment([right])


def _cut(rows):
    if len(rows)<2 or not all(rows):
        raise ValueError("two nonempty rows required")
    sizes=[len(row) for row in rows]
    return min(range(1,len(rows)),key=lambda i:max(prod(sizes[:i]),prod(sizes[i:])))


def _half(rows,reader,budget,reverse):
    """A state needs only the word facing the portion not yet scanned."""
    table={("",0):(0,())}
    trimmed=0
    for row in reversed(rows) if reverse else rows:
        stage={}
        items=[]
        for j,v in enumerate(row):
            seq=words(v["text"])
            if not seq:
                raise ValueError("all local versions need a word")
            items.append((v["cost"],seq[0],seq[-1],reader.fragment(seq),j))
        correction={}
        for (old,h),(d,path) in table.items():
            for cost,first,last,add,j in items:
                if d+cost>budget:
                    continue
                ends=(last,old) if reverse else (old,first)
                if ends not in correction:
                    correction[ends]=reader.crossing(*ends) if old else 0
                state=(first if reverse else last,h^add^correction[ends])
                candidate=(d+cost,(j,)+path if reverse else path+(j,))
                if state not in stage or candidate<stage[state]:
                    stage[state]=candidate
        if len(stage)>CAP:
            trimmed+=len(stage)-CAP
            stage=dict(sorted(stage.items(),key=lambda x:x[1])[:CAP])
        table=stage
    groups={}
    for (anchor,mask),entry in table.items():
        groups.setdefault(anchor,{})[mask]=entry
    return groups,trimmed


def prepare(rows,reader,budget):
    i=_cut(rows)
    left,t1=_half(rows[:i],reader,budget,False)
    right,t2=_half(rows[i:],reader,budget,True)
    return left,right,t1+t2


def select(reader,rows,search,budget,bits,value,priority=True):
    left,right,_=search
    targets=symbols(bits,value) if priority else [code(bits,value)]
    best=None
    for l,a in left.items():
        for r,b in right.items():
            cross=reader.crossing(l,r)^reader.shift
            swap=len(a)>len(b)
            small,large=(b,a) if swap else (a,b)
            for s in targets:
                target=s^cross
                for v,(cost,path) in small.items():
                    found=large.get(v^target)
                    if found is not None and found[0]+cost<=budget:
                        way=found[1]+path if swap else path+found[1]
                        rank=(found[0]+cost,way)
                        if best is None or rank<best:
                            best=rank
    if best is None:
        return None
    d,way=best
    text=" ".join(row[j]["text"] for row,j in zip(rows,way,strict=True))
    if reader.detect(text)!=(bits,value):
        raise ArithmeticError("independent read disagreement")
    return dict(text=text,choices=way,cost=d)


def parity_count(rows,budget,mode):
    """Exact cardinality of distinct binary incidence vectors, on small supports."""
    book={}
    def cell(key):
        return 1<<book.setdefault(key,len(book))
    def inside(seq):
        value=0
        for j,w in enumerate(seq):
            if mode=="single":
                value^=cell(w)
            elif j:
                value^=cell((seq[j-1],w))
        return value

    layer={("",0):0}
    for row in rows:
        nxt={}
        for v in row:
            seq=words(v["text"])
            add=inside(seq)
            for (prev,h),d in layer.items():
                cost=d+v["cost"]
                if cost>budget:
                    continue
                changed=h^add^(0 if mode=="single" else cell((prev,seq[0])))
                state=seq[-1],changed
                if state not in nxt or cost<nxt[state]:
                    nxt[state]=cost
        layer=nxt
    return len({h for _,h in layer})


def bounds(n,t):
    lam=n*t/SIZE
    return lam/(1.+lam-t/SIZE),min(1.,lam)
