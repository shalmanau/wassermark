"""Conservative Russian local rewrites on explicit pronouns and copied phrases."""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import re

from wassermark.wordcode import words


@lru_cache(maxsize=1)
def _morph():
    from pymorphy3 import MorphAnalyzer
    return MorphAnalyzer()


def _tag(word):
    return _morph().parse(word.lower())[0].tag


_SUBJECT=r"(?:я|он|она|мы|они)"
_YEAR=r"в [12][0-9]{3} году"
_FRAME=(r"(?:"+_YEAR+r"|в детстве|в юности|в школе|в университете|в институте|в колледже|"
        r"во время уч[её]бы|во время работы|после школы|после уч[её]бы|в свободное время|"
        r"в свободные дни|в выходные|по вечерам|по утрам|в те годы|в молодости|с тех пор|"
        r"сейчас|сегодня|теперь|тогда|сначала|потом|затем|позже|вскоре|иногда|часто)")
_START=re.compile(rf"(?:(?P<frame>{_FRAME}) )?(?P<subject>{_SUBJECT}) (?P<rest>.+)",re.I)
_AFTER=re.compile(rf"(?P<frame>{_FRAME}) (?P<rest>.+)",re.I)
_COORD=re.compile(r"(, а (?:затем|потом|после этого|также|ещ[её]) | и )")
_UNSAFE=re.compile(r"\b(?:если|хотя|без|не|ни|никогда|котор\w*|что|то|бы|но|чтобы|либо|или|когда|"
                   r"пока|так как|поскольку|потому|только|кроме|до|после|вместо|несмотря)\b",re.I)
_WORD=re.compile(r"[а-яё]+(?:-[а-яё]+)*",re.I)


@dataclass(frozen=True)
class Variant:
    text:str
    cost:int
    expanded:bool


def distance(x,y):
    prev=list(range(len(y)+1))
    for i,a in enumerate(x):
        row=[i+1]
        for j,b in enumerate(y):
            row.append(min(row[-1]+1,prev[j+1]+1,prev[j]+int(a!=b)))
        prev=row
    return prev[-1]


def upper(text):
    return text[0].upper()+text[1:]


def _vp(phrase,subject):
    if not phrase or _UNSAFE.search(phrase) or ',' in phrase:
        return None
    tokens=_WORD.findall(phrase)
    if len(tokens)<2:
        return None
    tags=[_tag(w) for w in tokens]
    verbs=[t for t in tags if t.POS=="VERB"]
    start=sum(1 for t in tags if t.POS=="ADVB")
    if len(verbs)!=1 or tags[0].POS!="VERB" and not(start and len(tags)>1 and tags[1].POS=="VERB"):
        return None
    if any(w.lower() in {"я","мы","он","она","они","ты","вы"} for w in tokens):
        return None
    v=verbs[0]
    if v.mood!="indc" or (v.number=="plur")!=(subject in ("мы","они")):
        return None
    if v.tense!="past" and v.person!=("1per" if subject in ("я","мы") else "3per"):
        return None
    return v


def _rewrites(sentence):
    if not re.fullmatch(r"[а-яёА-ЯЁ\d ,\-]+\.",sentence):
        return
    m=_START.fullmatch(sentence[:-1])
    if not m:
        return
    frame=(m["frame"] or "").lower()
    subject=m["subject"].lower()
    rest=m["rest"]
    if not frame and (m2:=_AFTER.fullmatch(rest)):
        frame,rest=m2["frame"].lower(),m2["rest"]
    pieces=_COORD.split(rest)
    if len(pieces) not in (1,3):
        return
    first=_vp(pieces[0],subject)
    if first is None:
        return
    lead=[subject]
    if frame:
        lead=[frame+" "+subject,subject+" "+frame]
    if len(pieces)==1:
        for start in lead:
            yield upper(start)+" "+rest+"."
        return
    a,link,b=pieces
    second=_vp(b,subject)
    if second is None or first.tense!=second.tense or first.gender!=second.gender:
        return
    sequence=link in {", а затем ",", а потом ",", а после этого "}
    links=(", а затем ",", а потом ",", после чего ") if sequence else (" и ",", а также ",", а ещё ")
    for start in lead:
        prefix=upper(start)+" "
        for lnk in links:
            yield prefix+a+lnk+b+"."
        if not sequence:
            yield prefix+"и "+a+", и "+b+"."
        tails=()
        if sequence:
            tails=("затем","потом","после этого")
        elif re.fullmatch(_YEAR,frame):
            tails=("в том же году",)
        elif not frame:
            tails=("кроме того,",)
        elif frame in {"сейчас","сегодня","теперь","в детстве","в юности","в молодости"}:
            tails=(frame+" также",)
        for t in tails:
            yield prefix+a+". "+upper(t)+" "+subject+" "+b+"."
            if t=="в том же году":
                yield prefix+a+". "+upper(subject)+" "+t+" "+b+"."


def alternatives(sentence):
    """The unchanged sentence is always first. Every variant keeps the final anchor."""
    tokens=words(sentence)
    seen={tuple(tokens)}
    result=[Variant(sentence,0,False)]
    for v in _rewrites(sentence):
        w=words(v)
        if tuple(w) in seen or not w or w[-1]!=tokens[-1]:
            continue
        if re.findall(r"\d+",v)!=re.findall(r"\d+",sentence):
            continue
        seen.add(tuple(w))
        result.append(Variant(v,distance(tokens,w),". " in v))
    return result


def lattice(source):
    return [alternatives(s) for s in re.split(r"(?<=[.!?])\s+",source.strip()) if s]
