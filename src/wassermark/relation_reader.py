"""R7. Allow a strict relation-based game in the same fixed-input test as R6."""
from dataclasses import dataclass
import math
from .combined import Hit, LIMIT
from .joint_reader import JointCosts, JointReader, JointScores
from .relation_payload import RelationGame, structural_cost


@dataclass(frozen=True)
class RelationCosts(JointCosts):
    game: float

    @property
    def total(self):
        if not self.game:
            return super().total
        return math.nextafter(math.fsum((self.examples,self.order,self.editorial,
                                        self.entities,self.game)),math.inf)


def allocate(base,s):
    if not 0<=s<=1:
        raise ValueError("Invalid relation price")
    if s==0 or math.nextafter(s,math.inf)>LIMIT:
        return base
    fields=dict(examples=0.,order=0.,editorial=0.,entities=0.,game=s)
    for name in ("examples","order","entities","editorial"):
        fields[name]=getattr(base,name)
        if RelationCosts(**fields).total>LIMIT:
            fields[name]=0.
    return RelationCosts(**fields)


class RelationReader(JointReader):
    def __init__(self,tokenizer,key,*,fast_scores=True):
        super().__init__(tokenizer,key,fast_scores=fast_scores)
        self.game=RelationGame(key.order)

    def evaluate(self,text):
        s=structural_cost(text)
        base=super().evaluate(text)
        costs=allocate(base.costs,s)
        if costs is base.costs:
            return base
        supported=base.structured
        hit=self.game.decode(text,alpha=LIMIT,soft=False)
        if hit.detected:
            if hit.p>costs.game:
                raise ArithmeticError("Game result exceeds preassigned budget")
            supported=(*supported,Hit("game",hit.bits,hit.value,hit.p))
        return JointScores(costs,supported,base.prose)


class RoutedReader(RelationReader):
    """R7b. An eligible game uses only the strict test, even when it abstains."""

    def evaluate(self,text):
        s=structural_cost(text)
        if not 0<s or math.nextafter(s,math.inf)>LIMIT:
            return JointReader.evaluate(self,text)
        costs=RelationCosts(0.,0.,0.,0.,s)
        hit=self.game.decode(text,alpha=LIMIT,soft=False)
        found=()
        if hit.detected:
            if hit.p>s:
                raise ArithmeticError("Game result exceeds preassigned budget")
            found=(Hit("game",hit.bits,hit.value,hit.p),)
        return JointScores(costs,found,Hit("prose",0,None,1.))


class ThemedReader(JointReader):
    """R7c. Preselect a single theme and permitted search depth in plain text."""

    def __init__(self,tokenizer,key,*,fast_scores=True):
        from .relation_picnic import JointGame
        super().__init__(tokenizer,key,fast_scores=fast_scores)
        self.game=JointGame(key.order)

    def evaluate(self,text):
        from .relation_picnic import public_search
        query=public_search(text,alpha=LIMIT)
        cost=query.cost
        if not 0<cost or math.nextafter(cost,math.inf)>LIMIT:
            return super().evaluate(text)
        costs=RelationCosts(0.,0.,0.,0.,cost)
        hit=query.decode(self.game)
        found=()
        if hit.detected:
            if hit.p>cost:
                raise ArithmeticError("Game result exceeds preassigned budget")
            found=(Hit("game",hit.bits,hit.value,hit.p),)
        return JointScores(costs,found,Hit("prose",0,None,1.))
