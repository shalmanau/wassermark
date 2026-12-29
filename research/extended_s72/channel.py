"""S72. A two-byte experiment on vectors of 40 public integer scores."""

from dataclasses import dataclass
from fractions import Fraction
from heapq import heappop, heappush
import json
from operator import index as integer
from pathlib import Path
import random


from .cyclic import CyclicIndex
from .index import N, M, Index, fact_blocks, free_index, repair


LEVELS={11:Fraction(1,100),15:Fraction(1,1000)}
CATALOG=json.loads(Path(__file__).with_name("mix.json").read_text())


def payload(m):
    if not 0<=m<M:
        raise ValueError("unassigned number")
    return None if m==0 else (m-1).to_bytes(2,"big")


def number(raw):
    if raw is None:
        return 0
    if not isinstance(raw,bytes) or len(raw)!=2:
        raise ValueError("use a marker or exactly two bytes")
    return 1+int.from_bytes(raw,"big")


def choose(rng,weights):
    total=sum(weights)
    if total<=0:
        raise ValueError("empty lottery")
    ticket=rng.randrange(total)
    for i,w in enumerate(weights):
        if ticket<w:
            return i
        ticket-=w
    raise AssertionError("exhausted tickets")


def validate_edges(forbidden):
    edges=tuple(tuple(integer(z) for z in pair) for pair in forbidden)
    if any(len(edge)!=2 for edge in edges):
        raise ValueError("use pairs")
    vertices=[z for pair in edges for z in pair]
    if len(set(vertices))!=len(vertices) or not set(vertices)<=set(range(N)):
        raise ValueError("forbidden pairs must be disjoint")
    return edges


def evidence(scores,k,limit,protected=True):
    """Public core center and extra candidates, with complete score ties.

    The first displaced coordinate gives every non-root node one parent.
    No set of O(C(n,k)) plans or O(sum(scores)) array is allocated.
    """
    s=tuple(integer(x) for x in scores)
    n=len(s)
    if not 1<=k<n or not 0<=limit<=65536:
        raise ValueError("uncontrolled problem size")
    order=sorted(range(n),key=lambda j:(-s[j],j))
    weights=[s[j] for j in order]
    top=frozenset(order[:k])
    core=1+k*(n-k) if protected else 0
    room=limit-core
    if room<0:
        raise ValueError("level too small for guaranteed recovery")
    if room==0:
        return top,(),0
    queue=[(-sum(weights[:k]),tuple(range(k)))]
    outside=[]
    popped=0
    while queue:
        neg_score,pos=heappop(queue)
        popped+=1
        if not protected or (k>=2 and pos[k-2]>=k):
            if len(outside)==room:
                while outside and outside[-1][0]==neg_score:
                    outside.pop()
                break
            outside.append((neg_score,pos))
        for j,t in enumerate(pos):
            if t+1 < (pos[j+1] if j+1<k else n):
                new=pos[:j]+(t+1,)+pos[j+1:]
                heappush(queue,(neg_score+weights[t]-weights[t+1],new))
            if t!=j:
                break
    return top,tuple(frozenset(order[t] for t in pos) for _,pos in outside),popped


@dataclass(frozen=True)
class Hit:
    raw: bytes | None
    plan: frozenset[int]
    priority: bool


@dataclass(frozen=True)
class Decision:
    result: Hit | None
    price: Fraction
    extra_count: int
    popped: int


class Book:
    """A fixed public simulation seed controls all independent random choices.

    balanced: the exact mixture. field: pair-count mixture over GF(41).
    compatible: uniform legal marks via a linear color weight, with hard
    exclusions on publicly specified pairs. No fallback to a different seed.
    """
    def __init__(self,seed,k=11,*,mode="balanced",forbidden=()):
        if k not in LEVELS or mode not in ("balanced","field","compatible"):
            raise ValueError("unsupported experiment")
        self.k,self.mode=k,mode
        self.forbidden=validate_edges(forbidden)
        if self.forbidden and mode!="compatible":
            raise ValueError("a filtered catalog needs its own law")
        rng=random.Random(seed)
        self.perm=rng.sample(range(1,N+1),N)
        self.inverse={x:i for i,x in enumerate(self.perm)}
        if mode=="balanced":
            design=CATALOG[str(k)]
            entry=design[choose(rng,[j["tickets"] for j in design])]
            self.index=CyclicIndex(k,entry)
        elif self.forbidden:
            if len(self.forbidden)>(1 if k==11 else 3):
                raise ValueError("outside supported content limits")
            self.index=Index(k,fact_blocks(self.perm,self.forbidden))
        else:
            self.index=free_index(k)
        counts=[int(x) for x in self.index.counts.flat]
        if min(counts)<M:
            raise ValueError("insufficient label count")
        weights=counts if mode=="compatible" else [x*(x-1) for x in counts]
        pos=choose(rng,weights)
        self.target=(pos if mode=="balanced" else divmod(pos,self.index.counts.shape[-1]))
        self.ranks=rng.sample(range(counts[pos]),M)
        self.assigned={v:i for i,v in enumerate(self.ranks)}

    def write(self,raw):
        labels=self.index.unrank(self.ranks[number(raw)],self.target)
        return frozenset(self.inverse[i] for i in labels)

    def _recognized(self,labels,primary):
        if labels is None:
            return None
        rank=self.index.rank(labels,self.target)
        m=self.assigned.get(rank)
        if m is None:
            return None
        return Hit(payload(m),frozenset(self.inverse[i] for i in labels), primary)

    def read_top(self,top):
        """Priority step only. Enforcing the public level belongs to read()."""
        top=frozenset(top)
        if len(top)!=self.k or min(top)<0 or max(top)>=N:
            raise ValueError("top list needs k different valid positions")
        labels=frozenset(self.perm[i] for i in top)
        invert=self.index.repair if self.mode=="balanced" else repair
        return self._recognized(invert(labels,self.target),True)

    def read(self,scores,*,alpha=None,protected=True,extra=True,reserve_cap=None):
        if len(scores)!=N:
            raise ValueError("exactly 40 scores required")
        level=LEVELS[self.k] if alpha is None else Fraction(str(alpha))
        if not 0<level<=Fraction(1,100):
            raise ValueError("experiment limited to at most 1%")
        limit=level*self.index.total//M
        h=1+self.k*(N-self.k) if protected else 0
        if reserve_cap is not None:
            allowed=integer(reserve_cap)
            if allowed<0:
                raise ValueError("use a nonnegative reserve")
            limit=min(limit,h+allowed)
        top,pool,popped=evidence(scores,self.k,limit if extra else min(h,limit),
                                 protected=protected)
        price=Fraction(M*(h+len(pool)),self.index.total)
        # When restrictions apply the count below deliberately includes
        # impossible plans. This upper bound still holds for every book.
        hit=self.read_top(top) if protected else None
        if not hit:
            for candidate in pool:
                found=self._recognized(frozenset(self.perm[i] for i in candidate),False)
                if found is not None:
                    if hit is not None:
                        hit=None
                        break
                    hit=found
        return Decision(hit,price,len(pool),popped)

