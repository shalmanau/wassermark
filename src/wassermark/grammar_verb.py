"""Experimental S30b/c. See research/grammar_example/VERB_PLAN.md.

Choose transfer or diverse in advance. Presence of an additional action
word is an independent semantic coordinate, not an instruction to select
the cheaper of two tests.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
import math
import unicodedata

from . import grammar_example as ge

V = 13
DIVERSE = (65,65,39)
SMALL = (13,13,3)
CAPACITY = (ge.Q,)*ge.ROLES + (V,)
# English past, Russian past m/f, additional recognition aliases
ACTIONS = (
    ("found","нашёл","нашла","discovered нашли находил находила обнаружил обнаружила обнаружили"),
    ("noticed","заметил","заметила","заметили замечал замечала"),
    ("saw","увидел","увидела","увидели видел видела видели"),
    ("bought","купил","купила","purchased купили покупал покупала приобрел приобрела приобрели"),
    ("carried","нёс","несла","несли носил носила"),
    ("hid","спрятал","спрятала","concealed спрятали прятал прятала скрыл скрыла"),
    ("lost","потерял","потеряла","misplaced потеряли утратил утратила"),
    ("brought","принёс","принесла","принесли приносил приносила"),
    ("held","держал","держала","держали удерживал удерживала"),
    ("dropped","уронил","уронила","уронили выронил выронила"),
    ("left","оставил","оставила","оставили оставлял оставляла"),
    ("examined","осмотрел","осмотрела","inspected осмотрели осматривал осматривала изучил изучила изучал изучала рассмотрел рассмотрела рассматривал рассматривала"),
    ("photographed","сфотографировал","сфотографировала","сфотографировали фотографировал фотографировала снял сняла"),
)


def normalized(text):
    return unicodedata.normalize("NFC",text.casefold()).replace("ё","е")


@lru_cache(maxsize=1)
def _lookup():
    if len(ACTIONS)!=V:
        raise ValueError("Invalid action count")
    result={}
    for i,(*forms,aliases) in enumerate(ACTIONS):
        for text in forms+aliases.split():
            w=normalized(text)
            if (not ge._WORD.fullmatch(w) or w in ge._load()[1]
                    or result.setdefault(w,i)!=i):
                raise ValueError(f"Conflicting action alias {text}")
    return result


def extract(text):
    old=ge.extract(text)
    lookup=_lookup()
    verbs=frozenset(lookup[w] for w in ge._WORD.findall(normalized(text)) if w in lookup)
    return old+(verbs,)


def render(row,lang="en"):
    sentence=ge.render(row[:-1],lang)
    idx=0 if lang=="en" else 1+ge.concepts(row[:-1])[2]["g"]
    old=f" {ACTIONS[0][idx]} "
    if sentence.count(old)!=1:
        raise ValueError("Unknown carrier")
    return sentence.replace(old,f" {ACTIONS[row[-1]][idx]} ")


def best(options):
    winner=ge.best([row[:-1] for row in options])
    return next((row for row in options if row[:-1]==winner),None)


@dataclass(frozen=True)
class Key:
    original: ge.GrammarKey = field(repr=False)
    actions: tuple[int,...] = field(repr=False)

    def __post_init__(self):
        if not isinstance(self.original,ge.GrammarKey) or sorted(self.actions)!=list(range(V)):
            raise ValueError("Six lexical tables and a separate action table required")

    @classmethod
    def demo(cls,seed):
        from numpy.random import default_rng
        return cls(ge.GrammarKey.demo(seed),
                   tuple(ge._sample(V,V,default_rng([907003,seed] if isinstance(seed,int)
                                                 else [907003,*seed]))))

    @classmethod
    def fresh(cls):
        return cls(ge.GrammarKey.fresh(),tuple(ge._sample(V,V,None)))


def _size(index,sizes):
    return sizes[0 if index==0 else 1 if index<=256 else 2]


def _total(sizes):
    return sizes[0]+256*sizes[1]+65536*sizes[2]


def profile(counts,*,mode,preferred=False):
    """Cost of accepting (incl. smaller nested event when preferred=True)."""
    if len(counts)!=7 or any(c<0 for c in counts):
        raise ValueError("Invalid profile")
    if mode=="transfer":
        num,den=ge.profile(counts[:6])
        if preferred and sorted(counts)==[0,0,1,1,1,1,1] and counts[-1]==1:
            den*=V
        return num,den
    if mode!="diverse":
        raise ValueError("Use transfer or diverse")
    holes=counts.count(0)
    pairs=counts.count(2)
    if max(counts)>2 or holes>2 or pairs>1 or holes+pairs>2:
        return 0,1
    den=math.prod(q for q,r in zip(CAPACITY,counts,strict=True) if r)
    size=_total(SMALL if holes==2 and preferred else DIVERSE)
    factor=1+sum(q-1 for q in CAPACITY) if not holes and not pairs else 1+pairs
    return size*factor,den


class Exercise:
    def __init__(self,key,*,mode):
        if not isinstance(key,Key):
            raise TypeError("Key required")
        if mode not in ("transfer","diverse"):
            raise ValueError("Use transfer or diverse")
        self.key=key
        self.mode=mode
        self.sizes=ge.SIZES if mode=="transfer" else DIVERSE
        self.inverse=ge.Exercise(key.original).inverse

    def word(self,index,t):
        if not 0<=index<ge.MESSAGES or not 0<=t<_size(index,self.sizes):
            raise ValueError("Unknown message or version")
        f=(t,index%ge.Q,index//ge.Q%ge.Q,index//(ge.Q*ge.Q))
        row=tuple(p[ge.evaluate(f,j+1,ge.Q)] for j,p in enumerate(self.key.original.tables))
        return row+(self.key.actions[(index+t)%V],)

    def proposals(self,data=None,*,rng=None):
        index=ge.message(data)
        for _ in range(256):
            choices=ge._sample(_size(index,self.sizes),3,rng)
            if len({t%V for t in choices})==3:
                return tuple(self.word(index,t) for t in choices)
        raise RuntimeError("Unable to sample actions")

    def generate(self,data=None,*,lang="en",rng=None):
        row=best(self.proposals(data,rng=rng))
        return None if row is None else render(row,lang)

    def detect(self,text,*,alpha=.001):
        return self.read(extract(text),alpha=alpha)

    def read(self,obs,*,alpha=.001):
        if not 0<alpha<1:
            raise ValueError("Invalid level")
        counts=tuple(map(len,obs))
        if not profile(counts,mode=self.mode)[0]:
            return ge.Reading(False,None,1.,"insufficient")
        certain,ambiguous=[],[]
        for j,s in enumerate(obs[:6]):
            if len(s)==1:
                certain.append((j+1,self.inverse[j][next(iter(s))]))
            elif len(s)>1:
                ambiguous=[(j+1,self.inverse[j][z]) for z in s]
        for extra in ([[x] for x in ambiguous] if ambiguous else [[]]):
            f=ge._finite(certain+extra,4,ge.Q)
            if f is None:
                continue
            t=f[0]
            m=f[1]+ge.Q*f[2]+ge.Q**2*f[3]
            if m>=ge.MESSAGES or t>=_size(m,self.sizes):
                continue
            row=self.word(m,t)
            observed=obs if self.mode=="diverse" else obs[:6]
            mismatches=sum(bool(s) and row[j] not in s for j,s in enumerate(observed))
            if mismatches>int(all(len(s)==1 for s in observed)):
                continue
            preferred=(row[-1] in obs[-1] if self.mode=="transfer" else t<_size(m,SMALL))
            num,den=profile(counts,mode=self.mode,preferred=preferred)
            p=math.nextafter(num/den,math.inf)
            if p<=alpha:
                return ge.Reading(True,ge.unpack(m),p,"payload" if m else "presence")
            return ge.Reading(False,None,p,"insufficient")
        return ge.Reading(False,None,1.,"outside")
