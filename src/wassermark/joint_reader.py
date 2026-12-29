"""R6. One decision for ordinary prose and four structural carriers."""
from dataclasses import dataclass,field
import math
import struct
from . import entities as ep
from .combined import CombinedKey, CombinedReader, Costs, Hit, LIMIT, Scores

FORMAT=b"R6.1\x00"
PARAMS=struct.Struct(">IIQ")
N=ep.Q


@dataclass(frozen=True)
class JointKey(CombinedKey):
    entities: ep.EntityKey=field(repr=False)

    @classmethod
    def _join(cls,k,e):
        return cls(k.prose,k.editorial,k.order,k.examples,e)

    @classmethod
    def demo(cls,seed):
        return cls._join(CombinedKey.demo(seed),ep.key(seed))

    @classmethod
    def fresh(cls):
        return cls._join(CombinedKey.fresh(),ep.key())

    def to_bytes(self):
        e=self.entities
        return (FORMAT + b"".join(bytes(p) for p in e.permutations)
                + PARAMS.pack(e.a,e.b,e.offset) + super().to_bytes())

    @classmethod
    def from_bytes(cls,raw):
        if not isinstance(raw,bytes) or not raw.startswith(FORMAT):
            raise ValueError("Not an R6 key")
        raw=raw[len(FORMAT):]
        if len(raw)<3*N+PARAMS.size:
            raise ValueError("Invalid R6 key length")
        perms=tuple(tuple(raw[i:i+N]) for i in range(0,3*N,N))
        params=PARAMS.unpack_from(raw,3*N)
        return cls._join(CombinedKey.from_bytes(raw[3*N+PARAMS.size:]),ep.EntityKey(perms,*params))


@dataclass(frozen=True)
class JointCosts(Costs):
    entities:float

    @property
    def total(self):
        if self.entities==0:
            return super().total
        x=math.fsum((self.examples,self.order,self.editorial,self.entities))
        return math.nextafter(x,math.inf)


def allocate(base,sizes):
    """Choose one attainable overlap tail from counts only, before testing hits."""
    cap=sum(min(n,2) for n in sizes)
    for t in range(4,cap+1):
        fee=ep.bound(sizes,t)
        costs=JointCosts(base.examples,base.order,base.editorial,fee)
        if costs.total<=LIMIT:
            return costs
    return JointCosts(base.examples,base.order,base.editorial,0.)


@dataclass(frozen=True)
class JointScores(Scores):
    def decide(self,alpha=.001,*,rule="support"):
        # R5's secondary "equal" comparator counts four branches, inapplicable here.
        if rule!="support":
            raise ValueError("Use the five-branch support rule")
        return super().decide(alpha,rule=rule)


class JointReader(CombinedReader):
    def __init__(self,tokenizer,key,*,fast_scores=True):
        if not isinstance(key,JointKey):
            raise ValueError("Joint reader requires a full R6 key")
        super().__init__(tokenizer,key,fast_scores=fast_scores)
        self.entities=ep.Reader(key.entities)

    def extend(self,base,facts):
        """Use only the public costs of R5 and the text's visible inventory for pricing."""
        costs=allocate(base.costs,tuple(map(len,facts)))
        supported=base.structured
        if costs.entities:
            z=self.entities.from_sets(facts,alpha=costs.entities)
            if z.detected:
                supported=(*supported,Hit("entities",z.bits,z.value,z.p))
        return JointScores(costs,supported,base.prose)

    def evaluate(self,text):
        return self.extend(super().evaluate(text),ep.extract(text))
