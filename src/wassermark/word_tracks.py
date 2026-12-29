"""S33. Certify one lexical edit with intra-word and cross-word observations."""
from __future__ import annotations

from bisect import bisect_right
from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache
import hashlib
from heapq import heappop,heappush
from math import inf,nextafter

from .local_certificate import QWEN_SERIALIZED
from .word_heads import Certificate, upper
from .word_track_race import TrackRace
from .wordcode import MIN_WORDS,words

M=1<<52


@lru_cache(maxsize=2)
def cutoffs(scale):
    """Integer inverse CDF with a conservative tie convention on the 52-bit grid."""
    if scale not in (1,3):
        raise ValueError("Expected 1 or 3")
    result=[]
    num=M
    while True:
        num*=2**scale-1
        survive=num>>((len(result)+1)*scale)
        if not survive:
            return tuple(result)
        result.append(M-survive)


@lru_cache(maxsize=8192)
def tail(n,s,scale=3):
    """Upper bound on a sum of independent, discretized geometric variates."""
    if scale==1:
        return upper(n,s)
    if scale!=3:
        raise ValueError("Expected 1 or 3")
    if n<=0 or s<=0:
        return 1.
    N=n+s-1
    # Factor out 7**s. Horner summation keeps large common powers out
    # of the inner exact divisions, notably on long control documents.
    total=term=1
    for j in range(1,n):
        term=term*(N-j+1)//j
        total=7*total+term
    total*=7**s
    return min(1.,nextafter(total/(1<<(3*N)),inf))


@dataclass(frozen=True)
class Track:
    head:int
    k:int
    inside:tuple[int,...]
    edge:int | None
    target:int | None

    @property
    def size(self):
        return len(self.inside)+int(self.target is not None)


class TrackReader:
    def __init__(self,race,*,mode="rim3",scale=3):
        if not isinstance(race,TrackRace):
            raise ValueError("Use a TrackRace")
        if hashlib.sha256(race.tok.to_str().encode()).hexdigest()!=QWEN_SERIALIZED:
            raise ValueError("Unverified word boundary rules")
        if mode not in ("rim3","rim1","first1","first3"):
            raise ValueError("Unknown observation rule")
        self.race=race
        self.rim=mode.startswith("rim")
        self.cap=int(mode[-1])
        self.scale=scale
        self.thresholds=cutoffs(scale)

    def rows(self,text):
        terms=words(text)
        ids=self.race.ids(" ".join(terms))
        starts=[i for i,t in enumerate(ids) if self.race.starts(t)]
        if len(starts)!=max(0,len(terms)-1):
            raise ValueError("Unexpected word boundaries")
        counts=defaultdict(int)
        tracks=[]
        for j,i in enumerate(starts):
            last=starts[j+1] if j+1<len(starts) else len(ids)
            h=ids[i]
            k=counts[h]
            counts[h]+=1
            inside=tuple(ids[i+1:min(last,i+1+self.cap-int(self.rim))])
            edge=last-1-i if self.rim or last-i<=self.cap else None
            target=ids[last] if edge is not None and last<len(ids) else None
            tracks.append(Track(h,k,inside,edge,target))
        return len(terms),tracks

    def point(self,r,shift,d,x):
        u=self.race.uniform((r.head,r.k+shift,d),x)
        return bisect_right(self.thresholds,int(u*M))

    def leave(self,r,shift=0):
        return 0 if r.target is None else self.point(r,shift,r.edge,r.target)

    def score(self,r,shift=0):
        return self.leave(r,shift)+sum(self.point(r,shift,d,x) for d,x in enumerate(r.inside))

    def detect(self,text):
        count,rows=self.rows(text)
        return (tail(sum(r.size for r in rows),sum(map(self.score,rows)),self.scale)
                if count>=MIN_WORDS else 1.)

    def certify(self,text):
        count,rows=self.rows(text)
        m=len(rows)
        n=sum(r.size for r in rows)
        values=list(map(self.score,rows))
        total=sum(values)
        clean=tail(n,total,self.scale) if count>=MIN_WORDS else 1.
        if count<MIN_WORDS:
            return Certificate(count,n,total,clean,1.,1.,1.)

        # Only the minimum score is needed at each possible number of cells.
        bounds={t:{} for t in ("ins","del","sub")}

        def save(tag,size,score):
            if score<0 or size<0:
                raise ArithmeticError("Negative bound")
            b=bounds[tag]
            b[size]=min(b.get(size,score),score)

        # Suffix changes in all selected positions of words with one given head.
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

        for s in range(m,-1,-1):
            # Insertion changes the preceding outgoing edge, or adds that edge
            # at the old end. Appending a word cannot increase any inner count.
            prev=self.leave(rows[s-1]) if s else 0
            added=self.cap
            if s==m:
                added+=int(rows[-1].edge is not None)-int(self.rim)
            save("ins",n+added,total-prev+cheapest())
            if not s:
                break
            j=s-1
            r=rows[j]
            prev_row=rows[j-1] if j else None
            change=prev_row is not None and prev_row.target is not None
            preserved=total-values[j]-(self.leave(prev_row) if change else 0)
            removed=preserved+minus[r.head]
            cap=self.cap-int(s==m and self.rim)
            save("sub",n-r.size+cap,min(preserved,removed+cheapest(r.head)))
            # The replacement boundary after a deletion is completely known.
            if change and s<m:
                removed+=self.point(prev_row,0,prev_row.edge,rows[s].head)
            save("del",n-r.size-int(change and s==m),removed)

            plus[r.head]+=self.score(r,1)-values[j]
            if r.k:
                minus[r.head]+=self.score(r,-1)-values[j]
            versions[r.head]=j
            heappush(heap,(plus[r.head],j,r.head))

        def limit(tag):
            return max(clean,max(tail(k,v,self.scale) for k,v in bounds[tag].items()))

        return Certificate(count,n,total,clean,limit("del") if count>MIN_WORDS else 1.,
                           limit("sub"),limit("ins"))
