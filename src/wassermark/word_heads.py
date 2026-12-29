"""S32. Presence-only evidence in ordinary LocalRace text, one lexical edit of unbounded length."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache
import hashlib
from heapq import heappop,heappush
from math import inf,nextafter

from .local_certificate import QWEN_SERIALIZED
from .local_race import LocalRace
from .wordcode import MIN_WORDS,words


@lru_cache(maxsize=16384)
def upper(n:int,s:int)->float:
    """Pr(Bin(n+s-1, 1/2)<n), conservative for truncated geometric scores."""
    if n<=0 or s<=0:
        return 1.
    N=n+s-1
    term=total=1
    for j in range(1,n):
        term=term*(N-j+1)//j
        total+=term
    return min(1.,nextafter(total/(1<<N),inf))


@dataclass(frozen=True)
class Head:
    token:int
    count:int
    next:int|None
    whole:bool


@dataclass(frozen=True)
class Certificate:
    count:int
    units:int
    score:int
    clean:float
    deletion:float
    substitution:float
    insertion:float

    @property
    def worst(self):
        return max(self.clean,self.deletion,self.substitution,self.insertion)


class HeadReader:
    """Only keep outgoing token transitions from the first subtoken after each word boundary."""

    def __init__(self,race):
        if not isinstance(race,LocalRace) or race.version!=1:
            raise ValueError("Expected LocalRace v1")
        if hashlib.sha256(race.tok.to_str().encode()).hexdigest()!=QWEN_SERIALIZED:
            raise ValueError("Unverified word boundary rules")
        self.race=race

    def rows(self,text):
        terms=words(text)
        coded=self.race.tok.encode(" ".join(terms),add_special_tokens=False)
        ids=coded.ids
        starts=[i for i,t in enumerate(coded.tokens) if t.startswith("Ġ")]
        if len(starts)!=max(0,len(terms)-1):
            raise ValueError("Unexpected lexical projection")
        count=defaultdict(int)
        heads=[]
        for j,i in enumerate(starts):
            x=ids[i]
            last=starts[j+1] if j+1<len(starts) else len(ids)
            heads.append(Head(x,count[x],ids[i+1] if i+1<len(ids) else None,i+1==last))
            count[x]+=1
        return len(terms),heads

    def z(self,h,shift=0):
        if h.next is None:
            return 0
        u=self.race.uniform((h.token,h.count+shift),h.next)
        k=int(u*(1<<52))  # exact bin midpoint
        return 52-((1<<52)-1-k).bit_length()

    def detect(self,text):
        count,rows=self.rows(text)
        if count<MIN_WORDS:
            return 1.
        return upper(len(rows)-int(rows[-1].whole),sum(map(self.z,rows)))

    def certify(self,text):
        count,rows=self.rows(text)
        m=len(rows)
        if m==0:
            return Certificate(count,0,0,1.,1.,1.,1.)
        values=list(map(self.z,rows))
        total=sum(values)
        n=m-int(rows[-1].whole)
        clean=upper(n,total) if count>=MIN_WORDS else 1.
        if count<MIN_WORDS:
            return Certificate(count,n,total,clean,1.,1.,1.)

        # Cost of shifting the occurrence numbers in the suffix [s,m).
        # The heap exposes the least cost except for one forbidden head.
        plus,minus=defaultdict(int),defaultdict(int)
        versions={}
        heap=[]

        def cheapest(excluded=None):
            while heap and versions[heap[0][2]]!=heap[0][1]:
                heappop(heap)
            if not heap:
                return 0
            if heap[0][2]!=excluded:
                return min(0,heap[0][0])
            entry=heappop(heap)
            best=cheapest()
            heappush(heap,entry)
            return best

        # Only the smallest total for each attainable number of terms is needed.
        bounds={t:{} for t in ("ins","del","sub")}

        def save(tag,size,score):
            if score<0 or size<0:
                raise ArithmeticError("Invalid head bound")
            b=bounds[tag]
            b[size]=min(b.get(size,total+score),score)

        for s in range(m,-1,-1):
            end_loss=int(s<m and rows[-1].whole)
            # Insert before s. Before the first word the old first word becomes
            # a new head. This is included by the s=0 relaxation.
            prev=values[s-1] if s and rows[s-1].whole else 0
            save("ins",m+1-end_loss,total-prev+cheapest())
            if s==0:
                break
            j=s-1
            r=rows[j]
            prev_single=j>0 and rows[j-1].whole
            preserved=total-values[j]-(values[j-1] if prev_single else 0)
            removed=preserved+minus[r.token]
            # Replacement by the same head cancels the shift completely.
            save("sub",m-end_loss,min(preserved,removed+cheapest(r.token)))
            if prev_single and s<m:
                prev=rows[j-1]
                removed+=self.z(Head(prev.token,prev.count,rows[s].token,True))
            last_empty=prev_single if s==m else end_loss
            save("del",m-1-int(last_empty),removed)

            plus[r.token]+=self.z(r,1)-values[j]
            if r.count:
                minus[r.token]+=self.z(r,-1)-values[j]
            versions[r.token]=j
            heappush(heap,(plus[r.token],j,r.token))

        def limit(tag):
            return max(clean,max(upper(k,v) for k,v in bounds[tag].items()))

        return Certificate(count,n,total,clean,limit("del") if count>MIN_WORDS else 1.,
                           limit("sub"),limit("ins"))
