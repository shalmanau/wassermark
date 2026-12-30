"""Experimental local editor for messages inside unabridged prose.

Only the writer loads models. The reader is wassermark.meaning_text.decode.
The linguistic scores rank plausible edits. They do not prove equivalence.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
import math
import re
import time
import threading

from .meaning_text import WORD_RE, Edit, apply, encode, estimate, words, width_for

_LINE = re.compile(r"[^\r\n]+")
_END = re.compile(r'''[.?!…]+[»”"')\]]*(?=\s+|$)''')
_RUS = re.compile("[а-яё]",re.I)
_ENG = re.compile("[a-z]",re.I)
_PROSE = re.compile(r"(?:https?://|www\.|\S+@\S+|\x00|\{\{|\[\[|\x60|</?\w+>)")
_LOCKED = re.compile(r'''«[^»]*»|“[^”]*”|"[^"]*"|\[[^\]]*\]|\([^)]*\)''')
_NUMBERS = re.compile(r"\d+(?:[.,:/-]\d+)*")
_ENTITY = re.compile(r"(?<!\w)[А-ЯЁA-Z][а-яёА-ЯЁA-Za-z-]*")


@dataclass
class Proposal:
    s: str
    t: str
    edit: Edit
    offset: int
    mode: str
    meta: dict | None = None
    fluency: float = -math.inf
    align: float | None = None
    alignment: float | None = None
    direct: float = -math.inf
    reverse: float = -math.inf

    @property
    def direction(self):
        return self.direct-self.reverse


def sentences(text):
    """Retain exact offsets. Never reassemble the document by joining sentences."""
    for line in _LINE.finditer(text):
        s=line.group()
        start=0
        for match in _END.finditer(s):
            end=match.end()
            if end<len(s) and re.search(r"\b(?:[А-ЯЁA-Z]|г|им|ул|др|тд|проф|гр|руб|тыс|гг|Mr|Mrs|Dr|Prof)\.$",s[start:end]):
                continue
            crop=s[start:end].strip()
            if crop:
                yield line.start()+s.index(crop,start,end),crop
            start=end
        crop=s[start:].strip()
        if crop:
            yield line.start()+s.index(crop,start),crop


def language(s):
    ru,en=len(_RUS.findall(s)),len(_ENG.findall(s))
    if ru>=en*2 and ru>=4:return "ru"
    if en>=ru*2 and en>=4:return "en"
    return None


def local_edit(s,t,offset,kind,cost):
    """Keep punctuation and spaces outside the smallest changed word span."""
    before,after=list(WORD_RE.finditer(s)),list(WORD_RE.finditer(t))
    if not before or not after or words(s)==words(t):
        return None
    if (s[:before[0].start()]!=t[:after[0].start()] or s[before[-1].end():]!=t[after[-1].end():]
            or _NUMBERS.findall(s)!=_NUMBERS.findall(t)
            or _LOCKED.findall(s)!=_LOCKED.findall(t)):
        return None
    n=min(len(before),len(after))
    i=0
    while i+1<n and s[:before[i+1].start()]==t[:after[i+1].start()]:
        i+=1
    j=1
    while i+j<n and s[before[-j-1].end():]==t[after[-j-1].end():]:
        j+=1
    a,b=before[i].start(),before[-j].end()
    v=t[after[i].start():after[-j].end()]
    if s[:a]+v+s[b:]!=t or any(x in s[a:b]+v for x in '.?!…\n\r'):
        return None
    return Edit(offset+a,offset+b,v,cost,kind)


def _records(s,offset,models,folder,lang):
    from .meaning_syntax import syntax_edits
    from .meaning_permute import permutations
    if (len(s)>620 or not 4<=len(words(s))<=75 or _PROSE.search(s) or
            any(s.count(a)!=s.count(b) for a,b in (('«','»'),('“','”'),('(',')'),('[',']')))
            or s.count('"')%2):
        return
    protected=[m.span() for m in _LOCKED.finditer(s)]
    seen=set()
    for mode,candidates in [
            ('strict',syntax_edits(s,lang,model_dir=folder)),
            ('order',permutations(s,lang,model_dir=folder) if lang=='ru' else ())]:
        for q in candidates:
            if q.text in seen:
                continue
            edit=local_edit(s,q.text,offset,q.kind,q.cost)
            if edit is None:
                continue
            seen.add(q.text)
            yield Proposal(s,q.text,edit,offset,mode)
    if lang!='ru':
        return
    for ed,meta in models.graph.edits(s):
        if not (meta['shared'] or meta['syn'] or meta['high']>=4):
            continue
        if any(a<ed.end and ed.start<b for a,b in protected):
            continue
        t=s[:ed.start]+ed.text+s[ed.end:]
        if t in seen:
            continue
        seen.add(t)
        edit=replace(ed,start=ed.start+offset,end=ed.end+offset)
        yield Proposal(s,t,edit,offset,'lex',meta)


def shortlist(r):
    if r.mode=='lex':
        return r.fluency>=-1.2 and r.meta['high']>=1
    return r.mode=='strict' or (r.fluency>=-2.6 and r.edit.cost<=3.35)


def accept(r):
    """S93 initial operating point, evaluated separately from the training data."""
    if not math.isfinite(r.direct) or not math.isfinite(r.reverse):
        return None
    if r.mode=='lex':
        evidence=r.meta['shared']+r.meta['syn']
        if (r.direct < -2.0 or r.reverse < -3.0 or r.fluency < -1.2
                or (evidence<1 and r.direct < -1.1) or r.meta['q'] < .68):
            return None
        loss=1.6+.12*r.edit.cost-.24*r.direct-.10*r.reverse-.18*r.fluency
    else:
        if r.mode!='strict' and (r.direction < -0.5 or r.fluency < -2.6 or r.edit.cost>2.3):
            return None
        if r.mode=='strict' and r.direction < -1.0:
            return None
        loss=1.2+.49*r.edit.cost-.10*r.direction-.10*r.fluency
    return replace(r.edit,cost=max(.55,loss))


class Editor:
    def __init__(self, path, *, seconds=120, threads=2):
        self.path=Path(path)
        self.seconds=seconds
        self.threads=threads
        self.models=None
        self.loading=threading.Lock()

    def load(self):
        with self.loading:
            if self.models is None:
                from .meaning_models import Models
                self.models=Models(self.path,threads=self.threads)
            return self.models

    def inspect(self,text, *, deadline=None, max_pairs=230):
        deadline=deadline or time.monotonic()+self.seconds
        models=self.load()
        proposals=[]
        try:
            for offset,s in sentences(text):
                if time.monotonic()>=deadline or len(proposals)>=3200:break
                lang=language(s)
                if lang:
                    proposals.extend(_records(s,offset,models,self.path/'parser',lang))
        finally:
            models.graph.parse.cache_clear()
        if proposals:
            models.compare(proposals,deadline)
            queue=[r for r in proposals if shortlist(r)]
            queue.sort(key=lambda r:(r.mode!='strict',r.edit.cost*.25-r.fluency))
            models.conditional(queue[:max_pairs],deadline)
        return proposals

    def hide(self,text,message):
        from .meaning_app import CannotWrite
        if language(text) not in ('ru','en'):
            raise CannotWrite("Сейчас можно обработать связный текст на русском или английском языке.")
        until=time.monotonic()+self.seconds
        records=self.inspect(text,deadline=until)
        edits=[ed for r in records if (ed:=accept(r)) is not None]
        if not edits:
            if time.monotonic()>=until:
                raise CannotWrite("Не хватило времени на проверку. Текст оставлен без изменений.")
            raise CannotWrite("Не нашлось подходящих правок без заметного риска для смысла. Исходный текст сохранён.")
        packet=encode(text,message,edits)
        if packet is not None:
            return packet
        cap=estimate(text,edits)
        if cap<width_for("а")-4:
            raise CannotWrite("Для буквы мало подходящих формулировок. Добавьте ещё несколько абзацев.")
        if cap+2<width_for(message):
            raise CannotWrite("Сообщение не помещается. Сократите его или добавьте текст.")
        raise CannotWrite("Не получилось надёжно записать это сообщение. Добавьте текст или сократите сообщение.")
