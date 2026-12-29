"""R8. One test for either an R7c game, S26/S17 events or the R6 family."""
from dataclasses import dataclass,field
import math
from . import entities as ep
from . import event_extra as lex
from .combined import Hit,LIMIT
from .event_code import EventKey,EXTENDED,shape,full_plan
from .event_text import EventText
from .joint_reader import JointCosts,JointKey,JointReader,JointScores
from .relation_picnic import JointGame,public_search
from .relation_reader import RelationCosts,ThemedReader

FORMAT=b"R8.1\x00"


@dataclass(frozen=True)
class UniversalKey(JointKey):
    events: EventKey=field(repr=False)

    def __post_init__(self):
        if not isinstance(self.events,EventKey) or self.events.q!=EXTENDED:
            raise ValueError("An R8 key requires three extended event dictionaries")

    @classmethod
    def _extend(cls,base,events):
        return cls(base.prose,base.editorial,base.order,base.examples,base.entities,events)

    @classmethod
    def demo(cls,seed):
        return cls._extend(JointKey.demo(seed),EventKey.demo(seed,q=EXTENDED))

    @classmethod
    def fresh(cls):
        return cls._extend(JointKey.fresh(),EventKey.fresh(q=EXTENDED))

    def to_bytes(self):
        return FORMAT+b"".join(bytes(row) for row in self.events.permutations)+super().to_bytes()

    @classmethod
    def from_bytes(cls,raw):
        if not isinstance(raw,bytes) or not raw.startswith(FORMAT):
            raise ValueError("Not an R8 key")
        buf=raw[len(FORMAT):]
        if len(buf)<3*EXTENDED:
            raise ValueError("Invalid R8 key length")
        perms=tuple(tuple(buf[i:i+EXTENDED]) for i in range(0,3*EXTENDED,EXTENDED))
        return cls._extend(JointKey.from_bytes(buf[3*EXTENDED:]),EventKey(perms))


@dataclass(frozen=True)
class EventCosts(JointCosts):
    events: float

    @property
    def total(self):
        return math.nextafter(math.fsum((self.entities,self.events)),math.inf)


def event_request(text):
    """Price a linked event and an older unordered account before looking at keys."""
    rows=lex.extract(text)
    _,_,cost=full_plan(*shape(rows))
    if not 0<cost or math.nextafter(cost,math.inf)>LIMIT:
        return None
    facts=ep.extract(text)
    counts=tuple(map(len,facts))
    costs=EventCosts(0.,0.,0.,0.,cost)
    for t in range(4,sum(min(x,2) for x in counts)+1):
        possible=EventCosts(0.,0.,0.,ep.bound(counts,t),cost)
        if possible.total<=LIMIT:
            costs=possible
            break
    return rows,facts,costs


def structured(costs,hit=None,name=None):
    decisions=()
    if hit is not None and hit.detected:
        if hit.p>getattr(costs,name):
            raise ArithmeticError("Structured result exceeds its public price")
        decisions=(Hit(name,hit.bits,hit.value,hit.p),)
    return JointScores(costs,decisions,Hit("prose",0,None,1.))


class UniversalReader(ThemedReader):
    """Use a tokenizer only for inputs reaching the ordinary R6 branch."""

    def __init__(self,tokenizer,key,*,fast_scores=True):
        if not isinstance(key,UniversalKey):
            raise ValueError("Use an R8 key with the universal reader")
        self.complete=tokenizer is not None
        if self.complete:
            super().__init__(tokenizer,key,fast_scores=fast_scores)
        else:
            self.game=JointGame(key.order)
            self.entities=ep.Reader(key.entities)
        self.events=EventText(key.events,version='insert')

    def evaluate(self,text):
        if not isinstance(text,str):
            raise TypeError("Provide plain text")
        query=public_search(text,alpha=LIMIT)
        if query.cost>0 and math.nextafter(query.cost,math.inf)<=LIMIT:
            costs=RelationCosts(0.,0.,0.,0.,query.cost)
            return structured(costs,query.decode(self.game),"game")
        request=event_request(text)
        if request is not None:
            rows,facts,costs=request
            hit=self.events.read(rows,alpha=costs.events)
            if hit.detected:
                return structured(costs,hit,"events")
            if costs.entities:
                hit=self.entities.from_sets(facts,alpha=costs.entities)
                return structured(costs,hit,"entities")
            return structured(costs)
        if not self.complete:
            raise ValueError("For other inputs supply --tokenizer or WM_TOKENIZER (Qwen3-0.6B tokenizer.json)")
        return JointReader.evaluate(self,text)
