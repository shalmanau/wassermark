"""S30d. Three bilingual realizations. No receiver-side additions."""
from __future__ import annotations

from dataclasses import dataclass
import math
from operator import index
import secrets

import numpy as np

from . import grammar_verb as gv
from .entities import normalize

# Dative via make_terms.parse/form, checked against the unchanged shared aliases.
DATIVE=tuple("""
театру кинотеатру музею галерее сцене студии библиотеке школе колледжу
университету академии лаборатории магазину офису банку фабрике складу
рынку пекарне кафе ресторану столовой отелю хостелу вокзалу аэропорту
платформе порту причалу гавани мосту туннелю перекрёстку автобусу
трамваю поезду кораблю больнице клинике аптеке церкви дворцу башне
памятнику фонтану площади парку саду площадке стадиону спортзалу бассейну
пляжу озеру реке пруду водопаду лесу ферме сараю маяку забору воротам
входу выходу скамейке лестнице
""".split())
WEAK_TIME=set("reception discussion inspection visit appointment operation rescue reunion filming audition".split())
WEAK_PROPERTY=set("bright pale ordinary rare strange elegant lightweight unusual beautiful".split())
USED=set("dirty wet damp torn crumpled broken cracked rusty".split())


def merit(row):
    score=gv.ge.merit(row[:6])
    if score is None:
        return None
    e,_,_,c,_,_=gv.ge.concepts(row[:6])
    return (score-18*(e["en"] in WEAK_TIME)-12*(c["en"] in WEAK_PROPERTY)
            -18*(c["en"] in USED and gv.ACTIONS[row[-1]][0]=="bought")+5*(row[3]<16))


def best(options):
    scored=((merit(r),-j,r) for j,r in enumerate(options))
    return max((t for t in scored if t[0] is not None),default=(None,None,None))[2]


def kind(row,style):
    if style not in (0,1,2):
        raise ValueError("Choose time, subject or place first")
    verb=gv.ACTIONS[row[-1]][0]
    if verb=="held":
        return 2
    if verb in ("carried","brought") and style==2:
        return 1
    return style


def render(row,lang,style):
    e,s,a,c,o,l=gv.ge.concepts(row[:6])
    action=gv.ACTIONS[row[-1]]
    verb=action[0]
    form=kind(row,style)
    if lang=="en":
        time="after "+("" if e["en"] in gv.ge._BARE else "the ")+e["en"]
        who=gv.ge._article(s["en"],a["en"])
        item=gv.ge._article(c["en"],o["en"])
        phrase=f"{who} {verb} {item}"+(" in one hand" if verb=="held" else "")
        prep={"carried":"past","brought":"to"}.get(verb,"near")
        place=f'{prep} the {l["en"]}'
        sentence=(f"{time}, {phrase} {place}",f"{phrase} {place} {time}",
                  f"{place}, {phrase} {time}")[form]
    elif lang=="ru":
        time=f'после {e["form"]}'
        who=f'{s["forms"][a["g"]]} {a["form"]}'
        item=f'{c["forms"][o["g"]]} {o["form"]}'
        v=action[a["g"]+1]+(" в руке" if verb=="held" else "")
        if verb=="brought":
            # к входу, ко входу are both attested, prefer ко before вх.
            dest=DATIVE[row[5]]
            place=("ко " if dest.startswith("вх") else "к ")+dest
        else:
            place=("мимо " if verb=="carried" else "возле ")+l["form"]
        sentence=(f"{time} {who} {v} {item} {place}",f"{who} {time} {v} {item} {place}",
                  f"{place} {time} {who} {v} {item}")[form]
    else:
        raise ValueError("Choose en or ru")
    return sentence[0].upper()+sentence[1:]+"."


KEY_BYTES=sum(gv.CAPACITY)
TIME_WORDS=frozenset(("after","following","после"))


class GrammarKey(gv.Key):
    """Unversioned key material for a surrounding versioned key envelope."""

    def to_bytes(self):
        return b"".join(bytes(t) for t in self.original.tables+(self.actions,))

    @classmethod
    def from_bytes(cls,raw):
        if not isinstance(raw,bytes) or len(raw)!=KEY_BYTES:
            raise ValueError(f"Expected {KEY_BYTES} grammar key bytes")
        q=gv.ge.Q
        base=tuple(tuple(raw[i:i+q]) for i in range(0,6*q,q))
        return cls(gv.ge.GrammarKey(base),tuple(raw[6*q:]))


@dataclass(frozen=True)
class Result:
    detected: bool
    bits: int
    value: int|None
    p: float
    reason: str


def _index(x):
    if isinstance(x,(bool,np.bool_)):
        raise ValueError("Boolean lengths or numbers are not supported")
    try:
        return index(x)
    except TypeError as exc:
        raise ValueError("Expected an integer") from exc


def _data(bits,value):
    bits=_index(bits)
    if bits==0 and value is None:
        return None
    if bits not in (8,16):
        raise ValueError("Choose a marker, one byte, or two bytes")
    value=_index(value)
    if not 0<=value<1<<bits:
        raise ValueError("Payload does not fit the selected length")
    return value.to_bytes(bits//8,"big")


def public(text,*,alpha=.001):
    """Select a public profile. Return (observation, allotted price), or None.

    Cost zero means this is grammar-like but the budget is insufficient.
    On a supported profile there must not be a fallback after key lookup.
    """
    if not 0<alpha<1:
        raise ValueError("Invalid level")
    if not isinstance(text,str):
        raise TypeError("Expected plain text")
    canonical=normalize(text)
    obs=gv.extract(canonical)
    counts=tuple(map(len,obs))
    n=sum(bool(c) for c in counts)
    if n<5 or (n==5 and TIME_WORDS.isdisjoint(gv.ge._WORD.findall(canonical))):
        return None
    for preferred in (False,True):
        num,den=gv.profile(counts,mode="transfer",preferred=preferred)
        if not num:
            return None
        cost=math.nextafter(num/den,math.inf)
        if cost<=alpha:
            return obs,cost
    return obs,0.


def support(text):
    return public(text) is not None


class Grammar:
    """One new grammar example with optional data. None means no suitable phrasing."""

    def __init__(self,key):
        if not isinstance(key,GrammarKey):
            raise ValueError("GrammarKey required")
        self.key=key
        self._code=gv.Exercise(key,mode="transfer")

    def write(self,bits=0,value=None,*,lang="ru",rng=None,style=None):
        if lang not in ("en","ru"):
            raise ValueError("Choose en or ru")
        if style is None:
            style=secrets.randbelow(3) if rng is None else int(rng.integers(3))
        if _index(style) not in range(3):
            raise ValueError("Choose one of three structures")
        row=best(self._code.proposals(_data(bits,value),rng=rng))
        return None if row is None else render(row,lang,style)

    def read(self,obs,*,alpha=.001):
        r=self._code.read(obs,alpha=alpha)
        value=int.from_bytes(r.data,"big") if r.data is not None else None
        return Result(r.detected,r.bits,value,r.p,r.reason)

    def detect(self,text,*,alpha=.001):
        req=public(text,alpha=alpha)
        if req is None or not req[1]:
            return Result(False,0,None,1.,"insufficient")
        return self.read(req[0],alpha=req[1])
