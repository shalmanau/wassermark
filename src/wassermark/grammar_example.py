"""S30. Experimental grammar examples with one recoverable semantic edit.

Only generate new examples where all six concepts are free. The mark refers
to the recognized words, not to the quality or authorship of a full answer.
See research/grammar_example for the plan, lexical licence and exact null.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
import json
import math
from pathlib import Path
import re
import secrets
import unicodedata

from .event_polynomial import _finite, evaluate

Q = 67
ROLES = 6
SIZES = (67,18,3)  # distinguish a marker, one byte, and two bytes
MESSAGES = 1+256+65536
LABELS = SIZES[0]+SIZES[1]*256+SIZES[2]*65536
_WORD = re.compile(r"[^\W\d_]+")
_BARE = frozenset(("breakfast","lunch","dinner","sunrise","sunset","filming","training"))
_ALPHABET = tuple(range(Q))


@lru_cache(maxsize=1)
def _load():
    terms = json.loads(Path(__file__).with_suffix(".json").read_bytes())
    if len(terms)!=ROLES or any(len(row)!=Q for row in terms):
        raise ValueError("Invalid vocabulary shape")
    lookup = {}
    for j,row in enumerate(terms):
        for i,record in enumerate(row):
            for word in record["aliases"]:
                if lookup.setdefault(word,(j,i))!=(j,i):
                    raise ValueError("Ambiguous grammar alias")
    return terms,lookup


def concepts(row):
    if len(row)!=ROLES or any(not 0<=i<Q for i in row):
        raise ValueError("Expect six concept IDs")
    return tuple(_load()[0][j][i] for j,i in enumerate(row))


def extract(text):
    if not isinstance(text,str):
        raise TypeError("Plain text required")
    lookup = _load()[1]
    obs = [set() for _ in range(ROLES)]
    for w in _WORD.findall(unicodedata.normalize("NFC",text.casefold()).replace("ё","е")):
        if w in lookup:
            j,i = lookup[w]
            obs[j].add(i)
    return tuple(frozenset(part) for part in obs)


def merit(row):
    event,_,actor,attribute,obj,location = concepts(row)
    if attribute["tag"]!="*" and set(attribute["tag"]).isdisjoint(obj["tag"]):
        return None
    t,p,l = [set(v["tag"]) for v in (event,actor,location)]
    affinity = 3*bool(t&l)+2*bool(p&l)+bool(t&p)
    easy = sum(max(len(v["en"]),len(v["ru"]))<=8 for v in concepts(row))
    return affinity*3+easy


def best(proposals):
    available = [(merit(row),-j,row) for j,row in enumerate(proposals)]
    return max((r for r in available if r[0] is not None),default=(None,None,None))[2]


def _article(adj,noun):
    word = "an" if adj[0] in "aeiou" else "a"
    return f"{word} {adj} {noun}"


def render(row, lang="en", *, explain=False):
    """Render a teaching example. Do not rely on fixed word order at reading."""
    e,s,a,c,o,l = concepts(row)
    if lang=="en":
        time = ("" if e["en"] in _BARE else "the ")+e["en"]
        who = _article(s["en"],a["en"])
        item = _article(c["en"],o["en"])
        sentence = f'After {time}, {who} found {item} near the {l["en"]}.'
        if explain:
            return (f'{sentence} Here “{s["en"]}” describes the {a["en"]} and '
                    f'“{c["en"]}” describes the {o["en"]}. The opening phrase tells us '
                    'when the discovery happened. The final phrase tells us where.')
        return sentence
    if lang=="ru":
        state = s["forms"][a["g"]]
        feature = c["forms"][o["g"]]
        verb = ("нашёл","нашла")[a["g"]]
        sentence = (f'После {e["form"]} {state} {a["form"]} {verb} '
                    f'{feature} {o["form"]} возле {l["form"]}.')
        if explain:
            return (f'{sentence} Слова «{state}» и «{feature}» называют признаки '
                    f'и служат определениями. Сочетание «после {e["form"]}» отвечает '
                    f'на вопрос «когда?», а «возле {l["form"]}» на вопрос «где?». '
                    'Это обстоятельства времени и места.')
        return sentence
    raise ValueError("Choose en or ru")


def message(data):
    if data is None:
        return 0
    if type(data) is not bytes or len(data) not in (1,2):
        raise ValueError("Use None for a marker, or exactly one or two bytes")
    return (1 if len(data)==1 else 257)+int.from_bytes(data,"big")


def unpack(index):
    if not 0<=index<MESSAGES:
        raise ValueError("Bad message")
    if index==0:
        return None
    return (index-1).to_bytes(1,"big") if index<=256 else (index-257).to_bytes(2,"big")


def variants(index):
    return SIZES[0 if index==0 else 1 if index<=256 else 2]


def _sample(count, k, rng):
    if rng is None:
        return secrets.SystemRandom().sample(range(count),k)
    return list(map(int,rng.permutation(count)[:k]))


def plain(rng=None):
    """Matched no-code proposals. Distinct in every column."""
    return tuple(zip(*(_sample(Q,3,rng) for _ in range(ROLES)),strict=True))


@dataclass(frozen=True)
class GrammarKey:
    tables: tuple[tuple[int,...], ...] = field(repr=False)

    def __post_init__(self):
        if len(self.tables)!=ROLES or any(tuple(sorted(t))!=_ALPHABET for t in self.tables):
            raise ValueError("Six independent tables of 67 entries required")

    @classmethod
    def fresh(cls):
        return cls(tuple(tuple(_sample(Q,Q,None)) for _ in range(ROLES)))

    @classmethod
    def demo(cls,seed):
        from numpy.random import default_rng
        rng = default_rng(seed)
        return cls(tuple(tuple(_sample(Q,Q,rng)) for _ in range(ROLES)))


def profile(counts, *, exact=False):
    """Numerator and denominator of the price, before consulting any key."""
    if len(counts)!=ROLES:
        raise ValueError("Bad shape")
    if exact:
        return (LABELS,Q**6) if tuple(counts)==(1,)*6 else (0,1)
    prices = {(1,1,1,1,1,1):(LABELS*(6*Q-5),Q**6),
              (0,1,1,1,1,1):(LABELS,Q**5),
              (0,1,1,1,1,2):(2*LABELS,Q**5),
              (1,1,1,1,1,2):(2*LABELS,Q**6),
              (0,0,1,1,1,1):(LABELS,Q**4)}
    return prices.get(tuple(sorted(counts)),(0,1))


def price(text, *, exact=False):
    return _cost(extract(text),exact)


def _cost(obs,exact):
    a,b=profile(tuple(map(len,obs)),exact=exact)
    return math.nextafter(a/b,math.inf) if a else 0.


@dataclass(frozen=True)
class Reading:
    detected: bool
    data: bytes|None
    p: float
    reason: str

    @property
    def bits(self):
        return 8*len(self.data or b"")


class Exercise:
    def __init__(self,key):
        if not isinstance(key,GrammarKey):
            raise TypeError("GrammarKey required")
        self.key = key
        self.inverse = tuple(tuple(table.index(i) for i in _ALPHABET) for table in key.tables)

    def word(self,index,offset):
        if not 0<=index<MESSAGES or not 0<=offset<variants(index):
            raise ValueError("Unknown message or version")
        f = (offset,index%Q,index//Q%Q,index//(Q*Q))
        return tuple(self.key.tables[j][evaluate(f,j+1,Q)] for j in range(ROLES))

    def proposals(self,data=None,*,rng=None):
        index = message(data)
        return tuple(self.word(index,t) for t in _sample(variants(index),3,rng))

    def generate(self,data=None,*,lang="en",rng=None,explain=False):
        row = best(self.proposals(data,rng=rng))
        if row is None:
            return None
        return render(row,lang,explain=explain)

    def detect(self,text,*,alpha=.001,exact=False):
        return self.read(extract(text),alpha=alpha,exact=exact)

    def read(self,obs,*,alpha=.001,exact=False):
        if not 0<alpha<1:
            raise ValueError("Invalid level")
        cost = _cost(obs,exact)
        if not 0<cost<=alpha:
            return Reading(False,None,1.,"insufficient")
        certain, ambiguous = [], []
        for j,s in enumerate(obs):
            if len(s)==1:
                certain.append((j+1,self.inverse[j][next(iter(s))]))
            elif len(s)>1:
                ambiguous = [(j+1,self.inverse[j][t]) for t in s]
        for extra in ([[x] for x in ambiguous] if ambiguous else [[]]):
            points = certain+extra
            f = _finite(points,4,Q)
            if f is None:
                continue
            if (extra or exact) and any(evaluate(f,x,Q)!=y for x,y in points):
                continue
            index = f[1]+Q*f[2]+Q*Q*f[3]
            if index<MESSAGES and f[0]<variants(index):
                return Reading(True,unpack(index),cost,"presence" if index==0 else "payload")
        return Reading(False,None,1.,"outside")
