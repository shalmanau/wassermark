"""Diagnostic rule transfer. The query requires no patches from its own source."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
import json
from pathlib import Path
import re

from wassermark.wordcode import words
from .patches import (_BLOCK, _RU, _capitalize, _morph, Patch, automatic, cut,
                      valid, versions)


_PROTECT = frozenset("""
не ни нет лишь только без почти ровно менее более примерно редко всегда никогда
часто иногда едва якобы мало много немало небольшой маленький малый крупный
большой огромный крошечный скромный замечательный лучший настоящий единственный
старый новый известный короткий первый последний любимый
""".split())
_SUBJ = {"он","она","я","мы","они"}
_NAMES = ("Name","Surn","Patr","Geox")
_LOC_PREP = {"в","во","у","на","из","по","до","после","к","за","через","с"}
_DULL = {"PREP","NPRO","CONJ","PRCL","INTJ"}
_FRAME = re.compile(
    r"(?:(?P<frame>(?:(?:в|во|у|на|по|до|после|к|за|через|с) (?:[а-яё]+ |\d+ ){0,3}[а-яё]+"
    r"|летом|зимой|осенью|весной|однажды|иногда|тогда|сначала|теперь|сейчас|впоследствии|"
    r"накануне|позже|вскоре|ежедневно|недавно|дома|здесь|там)) "
    r"(?P<sub>[а-яё]+)) (?P<verb>[а-яё]+)\b",re.I)


@lru_cache(maxsize=16384)
def morph(token):
    p = _morph().parse(token.lower())[0]
    return p.normal_form.replace("ё","е"),p.tag


def _name(token):
    return token[0].isupper() and any(label in morph(token)[1] for label in _NAMES)


def _upper_or_lower(token,first):
    if first:
        return _capitalize(token)
    return token if _name(token) else token.lower()


def frame_moves(s):
    """Move a single initial adjunct across a pronoun or a named subject."""
    match = _FRAME.match(s)
    if not match:
        return
    frame,subject,v = match.groups()
    if subject.lower() not in _SUBJ and not _name(subject):
        return
    if morph(v)[1].POS!="VERB":
        return
    if len(frame.split())>1:
        inside = [morph(w)[1].POS for w in frame.split()[1:]]
        if any(tag in ("VERB","INFN","CONJ","PREP","GRND") for tag in inside):
            return
        if inside[-1] not in ("NOUN","ADVB"):
            return
    lowered = frame[0].lower()+frame[1:]
    yield Patch(0,match.end("sub"),(_capitalize(subject)+" "+lowered,),"frame")
    # Replace an age expression only with an explicit same-person temporal clause.
    age = re.fullmatch(r"[Вв] ([а-яё]+|\d+) лет",frame)
    object_case = {"он":"ему","она":"ей","я":"мне","мы":"нам","они":"им"}
    if age and subject.lower() in object_case and (age[1].isdigit() or morph(age[1])[1].POS=="NUMR"):
        if subject.lower() in {"мы","они"}:
            return
        q = "Когда "+object_case[subject.lower()]+" было "+age[1]+" лет, "+subject.lower()
        yield Patch(0,match.end("sub"),(q,),"age")


def signature(w):
    lemma,t = morph(w)
    if t.POS=="NOUN" and not _name(w):
        return ("noun",t.case,t.number)
    if t.POS=="ADJF":
        return ("adj",t.case,t.number)
    if t.POS=="VERB":
        return ("verb",t.tense,t.aspect,t.number,t.person)
    if w.lower() in _SUBJ:
        return ("subj",)
    return ("word",lemma)


def old_pairs(base=None):
    """Twenty unanimously accepted S61 pairs, then short local changed cores."""
    if base is None:
        base = Path(__file__).parent.parent/"counterfactual_s61"
    records = json.loads((base/"candidates.json").read_text())["records"]
    reviews = json.loads((base/"reviews.json").read_text())
    for key in reviews["1"]["marks"]:
        if not all(r["marks"][key]["grade"]=="111" for r in reviews.values()):
            continue
        i,j = map(int,key.split("-"))
        item = records[i]
        version = next(t["text"] for t in item["proposals"] if t["index"]==j)
        a,b = item["source"].strip(".").split(),version.strip(".").split()
        while a and b and a[0]==b[0]:
            a,b = a[1:],b[1:]
        while a and b and a[-1]==b[-1]:
            a,b = a[:-1],b[:-1]
        if a and b:
            yield " ".join(a)," ".join(b)


@dataclass(frozen=True)
class Rules:
    literal: dict
    order: dict


def train(pairs):
    """Only contiguous replacement cores and witnessed order changes."""
    literal,order = {},{}
    for old,new in pairs:
        if not all(re.fullmatch(r"[а-яёА-ЯЁ]+(?: [а-яёА-ЯЁ]+){0,7}",x) for x in (old,new)):
            continue
        a,b = old.split(),new.split()
        if any(_name(w) for w in a+b):
            continue
        a,b = [w.lower() for w in a],[w.lower() for w in b]
        if a==b or (len(a)==1 and morph(a[0])[1].POS in _DULL):
            continue
        literal.setdefault(tuple(a),set()).add(" ".join(b))
        if (len(a)>=2 and len(set(a))==len(a) and sorted(a)==sorted(b)
                and any(t in _SUBJ or t in _LOC_PREP for t in a)
                and not any(morph(w)[1].POS in ("CONJ","PRCL") for w in a)):
            perm = tuple(a.index(w) for w in b)
            slots = tuple(signature(w) for w in a)
            order.setdefault(slots,set()).add(perm)
    return Rules(literal,order)


def learned(s,rules):
    tokens = list(_RU.finditer(s))
    for k,start in enumerate(tokens):
        if start.start() and s[start.start()-1] in "-‐‑":
            continue
        for n in range(1,min(8,len(tokens)-k)+1):
            window = tokens[k:k+n]
            end = window[-1].end()
            section = s[start.start():end]
            if section!=" ".join(t.group() for t in window):
                break
            if end<len(s) and s[end] in "-‐‑":
                continue
            if any(_name(t.group()) for t in window):
                break
            seq = tuple(w.group().lower() for w in window)
            for form in sorted(rules.literal.get(seq,())):
                q = _capitalize(form) if not start.start() else form
                yield Patch(start.start(),end,(q,),"literal")
            slots = tuple(signature(t.group()) for t in window)
            for order in sorted(rules.order.get(slots,())):
                q = " ".join(_upper_or_lower(window[t].group(),j==0 and start.start()==0)
                             for j,t in enumerate(order))
                yield Patch(start.start(),end,(q,),"order")


def transfer(sentence,rules):
    s = sentence.lstrip()
    if not s or _BLOCK.search(s):
        return []
    found = automatic(s)+list(frame_moves(s))+list(learned(s,rules))
    offset = len(sentence)-len(s)
    merged = {}
    for p in found:
        if not valid(s,p):
            continue
        forms,kind = merged.setdefault((p.start,p.end),([],p.kind))
        for x in p.forms:
            if all(words(x)!=words(t) for t in forms):
                forms.append(x)
    return [Patch(a+offset,b+offset,tuple(forms[:3]),kind)
            for (a,b),(forms,kind) in sorted(list(merged.items())[:5])]


def _signature(seq):
    byword = Counter()
    protected = Counter()
    adj,gen = 0,0
    for w in seq:
        lemma,t = morph(w)
        if lemma in _PROTECT:
            protected[lemma] += 1
        if t.POS not in _DULL or len(w)>3 or w in _SUBJ:
            byword[lemma] += 1
        adj += t.POS=="ADJF"
        gen += t.POS=="NOUN" and t.case=="gent"
    return byword,protected,adj,gen


def _lag(seq):
    start,best = None,0
    for j,w in enumerate(seq):
        if w in _SUBJ:
            start = j
        if start is not None and morph(w)[1].POS=="VERB":
            best = max(best,j-start-1)
            start = None
    return best


def _dangling(text):
    for m in re.finditer(r",\s*(?:чтобы|когда|как)\s+([^,.;:!?]+)",text,re.I):
        seq = words(m[1])
        for i,w in enumerate(seq[:-1]):
            if w=="и" and morph(seq[i+1])[1].POS=="VERB":
                return True
    return False


def _focus(a,b):
    if sorted(a)!=sorted(b) or a[-1]==b[-1] or morph(b[-1])[1].POS!="NOUN":
        return False
    return (any(w in _LOC_PREP for w in a[-3:-1]) and
            any(w in _LOC_PREP for w in b[-4:-2]) and b[-1] in a[:-2])


def guard(original, variant):
    if not variant.edits:
        return None
    x,y = original.seq,variant.seq
    a,old,nadj,ngen = _signature(x)
    b,new,madj,mgen = _signature(y)
    if old!=new:
        return "scope"
    if madj>nadj and mgen<ngen:
        return "genitive"
    if any(v>max(1,a[k]) for k,v in b.items()):
        return "repeat"
    if _lag(y)>max(4,_lag(x)):
        return "pileup"
    if _dangling(variant.text) and not _dangling(original.text):
        return "clause"
    if _focus(x,y):
        return "focus"
    if y[:2]==("после","этого") and x[:2]!=y[:2]:
        return "reference"
    return None


def _heading(v):
    return {morph(w)[0] for w in v.seq[:3] if len(w)>=3 and morph(w)[1].POS not in _DULL}


def filtered(sentences,edits):
    """Conservative product. Compare new headings to retained left neighbors
    and to the source on the right, so later fallback never breaks the test.
    """
    base = [versions(s,p) for s,p in zip(sentences,edits,strict=True)]
    losses = Counter()
    rows = []
    for i,options in enumerate(base):
        keep = [options[0]]
        for v in options[1:]:
            bad = guard(options[0],v)
            if i and any((_heading(v)&_heading(left))-
                         (_heading(options[0])&_heading(base[i-1][0])) for left in rows[-1]):
                bad = bad or "neighbor"
            if i+1<len(base) and (_heading(v)&_heading(base[i+1][0]))-_heading(options[0]):
                bad = bad or "neighbor"
            if bad:
                losses[bad] += 1
            else:
                keep.append(v)
        rows.append(keep)
    return rows,dict(losses)
