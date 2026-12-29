"""R10, S30d if publicly applicable and R9b otherwise, including an abstention."""
from dataclasses import dataclass,field

from . import grammar_structure as gs
from .combined import CombinedResult,Hit
from .daylight_reader import CautiousReader,DaylightKey
from .joint_reader import JointCosts,JointScores

FORMAT=b"R10.1\x00"


@dataclass(frozen=True)
class ExerciseKey(DaylightKey):
    grammar:gs.GrammarKey=field(repr=False)

    def __post_init__(self):
        super().__post_init__()
        if not isinstance(self.grammar,gs.GrammarKey):
            raise ValueError("An R10 key requires a grammar vocabulary")

    @classmethod
    def _attach(cls,k,g):
        return cls(k.prose,k.editorial,k.order,k.examples,k.entities,k.events,k.cities,g)

    @classmethod
    def demo(cls,seed):
        return cls._attach(DaylightKey.demo(seed),gs.GrammarKey.demo(seed))

    @classmethod
    def fresh(cls):
        return cls._attach(DaylightKey.fresh(),gs.GrammarKey.fresh())

    def to_bytes(self):
        return FORMAT+self.grammar.to_bytes()+super().to_bytes()

    @classmethod
    def from_bytes(cls,raw):
        end=len(FORMAT)+gs.KEY_BYTES
        if not isinstance(raw,bytes) or not raw.startswith(FORMAT) or len(raw)<=end:
            raise ValueError("Invalid R10 key")
        return cls._attach(DaylightKey.from_bytes(raw[end:]),gs.GrammarKey.from_bytes(raw[len(FORMAT):end]))


@dataclass(frozen=True)
class ExerciseCosts(JointCosts):
    grammar:float

    @property
    def total(self):
        return self.grammar


@dataclass(frozen=True)
class NestedScores(JointScores):
    """The verb-supported event is contained in the four-primary-role event."""
    def decide(self,alpha=.001,*,rule="support"):
        if rule!="support" or alpha not in (.001,.01):
            raise ValueError("Use the support rule with .001 or .01")
        if not self.structured:
            return CombinedResult(False,0,None,1.,"outside",())
        hit,=self.structured
        if hit.p>self.costs.total:
            raise ArithmeticError("Invalid grammar price")
        if hit.p>alpha:
            return CombinedResult(False,0,None,hit.p,"outside",())
        return CombinedResult(True,hit.bits,hit.value,hit.p,
                              "payload" if hit.bits else "presence",("grammar",))


class ExerciseReader(CautiousReader):
    def __init__(self,tokenizer,key,*,fast_scores=True):
        if not isinstance(key,ExerciseKey):
            raise ValueError("Use an R10 key")
        super().__init__(tokenizer,key,fast_scores=fast_scores)
        self.grammar=gs.Grammar(key.grammar)

    @staticmethod
    def select_grammar(text):
        return gs.public(text,alpha=.01)

    def evaluate(self,text):
        request=self.select_grammar(text)
        if request is None:
            return super().evaluate(text)
        obs,price=request
        costs=ExerciseCosts(0.,0.,0.,0.,price)
        hits=()
        if price:
            r=self.grammar.read(obs,alpha=price)
            if r.detected:
                hits=(Hit("grammar",r.bits,r.value,r.p),)
        return NestedScores(costs,hits,Hit("prose",0,None,1.))


def close_roles(text):
    """Public feasibility only. Neither candidate ranking nor keyed matching in windows."""
    words=gs.gv.ge._WORD.findall(gs.normalize(text))
    last=[-18]*8
    for i,w in enumerate(words):
        term=gs.gv.ge._load()[1].get(w)
        if term is not None:
            last[term[0]]=i
        elif w in gs.gv._lookup():
            last[6]=i
        elif w in gs.TIME_WORDS:
            last[7]=i
        else:
            continue
        if sum(j>i-17 for j in last)>=6:
            return True
    return False


def local_request(text):
    req=gs.public(text,alpha=.01)
    return req if req is not None and close_roles(text) else None


class LocalExerciseReader(ExerciseReader):
    """R10b. Read the full document only once, behind a public proximity check."""
    select_grammar=staticmethod(local_request)


def complete_request(text):
    req=gs.public(text,alpha=.01)
    if req is None:
        return None
    if all(len(vals)==1 for vals in req[0]) or close_roles(text):
        return req
    return None


class CompleteExerciseReader(ExerciseReader):
    """R10c. Exact seven-role coverage can be dispersed across an explanation."""
    select_grammar=staticmethod(complete_request)
