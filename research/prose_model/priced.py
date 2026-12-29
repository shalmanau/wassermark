"""Exact minimum stylistic price under a separate finite edit budget.

The detector reads only the displayed word sequence and a prespecified profile.
For this research control the two budgets are alternatives, never a union.
"""
from __future__ import annotations

from collections import Counter,defaultdict
from dataclasses import dataclass

from wassermark.wordcode import words
from .anchors import Reader, _cut, decode
from .codec import OUTCOMES, CAP, code, unpack

OFFSET=527360
TOTAL_WIDE=8*OUTCOMES+1024*26**2


def wide_decode(s):
    if 0<=s<8*OUTCOMES:
        return unpack(s>>3)
    if OFFSET<=s<OFFSET+1024*26**2:
        i,j=divmod((s-OFFSET)>>10,26)
        return 16,256*(97+i)+97+j
    return None


@dataclass(frozen=True)
class PricedReader(Reader):
    wide:bool=True

    def detect(self,text):
        seq=words(text)
        if not seq:
            return None
        index=self.shift^self.fragment(seq)
        return (wide_decode if self.wide else decode)(index)


def blocks(wide,bits,value,priority=True):
    """Fixed high digits, wildcard low digits. Exact cover of the target symbols."""
    s=code(bits,value)
    yield (s,3 if wide else 0)
    if bits!=16 or not priority:
        return
    a,b=divmod(value,256)
    if not (97<=a<=122 and 97<=b<=122):
        return
    pair=26*(a-97)+b-97
    if wide:
        yield (OFFSET//1024+pair,10)
    else:
        # The old alphabet starts at an unaligned boundary. Dyadic partition.
        start=OUTCOMES+64*pair
        stop=start+64
        while start<stop:
            width=min((start&-start).bit_length(),(stop-start).bit_length())-1
            yield start>>width,width
            start+=1<<width


def private_vectors(rows):
    """For each sentence keep coordinates observable nowhere else or at joins."""
    support=defaultdict(set)
    endings=set()
    all_pairs=[]
    for i,group in enumerate(rows):
        choices=[]
        previous=endings
        endings=set()
        for v in group:
            seq=words(v["text"])
            if not seq:
                raise ValueError("empty sentence")
            for last in previous:
                support[last,seq[0]].add(None)
            endings.add(seq[-1])
            parity=set()
            for a,b in zip(seq,seq[1:]):
                support[a,b].add(i)
                parity.symmetric_difference_update([(a,b)])
            choices.append(parity)
        all_pairs.append(choices)
    return [[frozenset(edge for edge in parity if support[edge]=={i})
             for parity in row] for i,row in enumerate(all_pairs)]


def cardinality(rows,budget,price_cap=None,private=True):
    """Private-coordinate lower or formal-text upper bound via count polynomials."""
    signatures=private_vectors(rows) if private else [range(len(row)) for row in rows]
    dp=Counter({(0,0):1})
    for row,sigs in zip(rows,signatures,strict=True):
        best={}
        for v,s in zip(row,sigs,strict=True):
            pair=(v["price"] if price_cap is not None else 0,v["cost"])
            if s not in best or pair<best[s]:
                best[s]=pair
        weights=Counter(best.values())
        nxt=Counter()
        for (u,d),m in dp.items():
            for (p,e),n in weights.items():
                if d+e<=budget and (price_cap is None or u+p<=price_cap):
                    nxt[u+p,d+e]+=m*n
        dp=nxt
    return sum(dp.values())


class ResourceLimit(Exception):
    pass


def branch(rows,reader,budget,weighted,reverse,cap):
    # Consolidating equal digests at different edit distances can lose feasible optima.
    states={("",0,0):(0,())}
    for row in reversed(rows) if reverse else rows:
        layer={}
        options=[]
        for j,v in enumerate(row):
            seq=words(v["text"])
            if not seq:
                raise ValueError("empty sentence")
            price=v["price"] if weighted else v["cost"]
            options.append((v["cost"],price,seq[0],seq[-1],reader.fragment(seq),j))
        joins={}
        for (anchor,mask,d),(score,path) in states.items():
            for edits,price,first,last,label,j in options:
                if d+edits>budget:
                    continue
                ends=(last,anchor) if reverse else (anchor,first)
                if ends not in joins:
                    joins[ends]=reader.crossing(*ends) if anchor else 0
                state=(first if reverse else last,mask^label^joins[ends],d+edits)
                rank=score+price,(j,)+path if reverse else path+(j,)
                if state not in layer or rank<layer[state]:
                    layer[state]=rank
                if len(layer)>cap:
                    raise ResourceLimit("exact search exceeded its state limit")
        states=layer
    groups=defaultdict(list)
    for (anchor,mask,d),(score,path) in states.items():
        groups[anchor].append((mask,score,d,path))
    return groups


def prepare(rows,reader,budget,weighted=True,cap=CAP):
    cut=_cut(rows)
    return branch(rows[:cut],reader,budget,weighted,False,cap),branch(rows[cut:],reader,budget,weighted,True,cap)


def lookup(reader,search,budget,targets):
    # The prefix lookup keeps every distance until the other half's cost is known.
    left,right=search
    best=None
    for anchor,group in right.items():
        for symbol,width in targets:
            table=defaultdict(list)
            for mask,score,d,path in group:
                table[mask>>width].append((score,d,path))
            for candidates in table.values():
                candidates.sort()
            for previous,items in left.items():
                need=symbol^((reader.shift^reader.crossing(previous,anchor))>>width)
                for mask,score,d,path in items:
                    for p,e,tail in table.get(need^(mask>>width),()):
                        if d+e<=budget:
                            rank=score+p,d+e,path+tail
                            if best is None or rank<best:
                                best=rank
                            break
    return best


def select(reader,rows,search,budget,bits,value,priority=True):
    best=lookup(reader,search,budget,list(blocks(reader.wide,bits,value,priority)))
    if best is None:
        return None
    score,distance,way=best
    output=" ".join(row[j]["text"] for row,j in zip(rows,way,strict=True))
    if reader.detect(output)!=(bits,value):
        raise ArithmeticError("word-only verification failed")
    return dict(text=output,choices=way,cost=distance,score=score,
                price=sum(row[j]["price"] for row,j in zip(rows,way,strict=True)))
