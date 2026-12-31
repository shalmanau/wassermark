"""Experimental local editor for messages inside unabridged prose.

Only the writer loads models. The reader is wassermark.meaning_protocol.read.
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
        locked=iter(_LOCKED.finditer(s))
        region=next(locked,None)
        for match in _END.finditer(s):
            end=match.end()
            while region and region.end()<=match.start():
                region=next(locked,None)
            if region and region.start()<=match.start() and end<region.end():
                continue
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


def grammar(s,offset,folder,lang):
    from .meaning_constructions import construction_edits
    if lang!='ru' or _PROSE.search(s) or s.startswith(('—','–','-','«','"')):
        return
    for q in construction_edits(s,lang,model_dir=folder):
        kind=q.kind.removeprefix('construction-').removeprefix('local-')
        if kind in {'additive','purpose'}:
            continue
        edit=local_edit(s,q.text,offset,q.kind,q.cost)
        if edit is not None:
            yield Proposal(s,q.text,edit,offset,'grammar')


def _space_view(s):
    """Provide one space per gap for parsing, retaining original character offsets."""
    view=[]
    at=[0]
    for m in re.finditer(r"\s+|\S",s):
        v=m.group()
        view.append(' ' if v.isspace() else v)
        at.append(m.end())
    return ''.join(view),at


def _restore(s,view,at,q,offset):
    change=local_edit(view,q.text,0,q.kind,q.cost)
    if change is None:return
    left,right=at[change.start],at[change.end]
    value=change.text
    # Spaces inside a moved phrase belong to the old neighbours. Keep
    # untouched spans byte-for-byte, never move nonbreaking spaces to a
    # different pair of words, and never encode information in spacing.
    t=s[:left]+value+s[right:]
    edit=local_edit(s,t,offset,q.kind,q.cost)
    if edit:
        return edit,t


def _records(s,offset,models,folder,lang,include_grammar=True):
    from .meaning_syntax import syntax_edits
    from .meaning_permute import permutations
    if include_grammar:
        yield from grammar(s,offset,folder,lang)
    if (len(s)>620 or not 4<=len(words(s))<=75 or _PROSE.search(s) or
            any(s.count(a)!=s.count(b) for a,b in (('«','»'),('“','”'),('(',')'),('[',']')))
            or s.count('"')%2):
        return
    protected=[m.span() for m in _LOCKED.finditer(s)]
    seen=set()
    view,at=_space_view(s)
    for mode,candidates in [
            ('strict',syntax_edits(view,lang,model_dir=folder)),
            ('order',permutations(view,lang,model_dir=folder) if lang=='ru' else ())]:
        for q in candidates:
            restored=_restore(s,view,at,q,offset)
            if not restored:
                continue
            edit,t=restored
            if t not in seen:
                seen.add(t)
                yield Proposal(s,t,edit,offset,mode)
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
    if r.mode=='grammar':
        return replace(r.edit,cost=.5+.7*r.edit.cost)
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


def _bits(n):
    suffix="бита" if n%10 in (2,3,4) and n%100 not in (12,13,14) else "бит"
    return f"{n} {suffix}"


def allowed(r):
    """Apply the stricter S106 operating point on top of the frozen v2 score."""
    if r.mode=='lex':
        if r.meta['shared']+r.meta['syn']<2 or r.reverse < -2.0:
            return None
    if r.mode=='order' and r.edit.kind.endswith('-local'):
        return None
    return accept(r)


def worth_scoring(r):
    """Cheap necessary conditions. No threshold depends on the message."""
    if r.mode=='lex':
        return r.meta['shared']+r.meta['syn']>=2 and r.meta['high']>=1 and r.meta['q']>=.68
    if r.mode=='order':
        return r.edit.cost<=2.3 and not r.edit.kind.endswith('-local')
    return r.mode=='strict'


def upper_bound(edits):
    """At most one choice per start, even before checking other collisions."""
    from collections import Counter
    return sum(math.log2(k+1) for k in Counter(e.start for e in edits).values())


def _progress(stage):
    pass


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

    def inspect(self,text, *, deadline=None, max_pairs=230, include_grammar=True,
                practical=False, progress=_progress, minimum=None, fixed=(), style=False):
        deadline=deadline or time.monotonic()+self.seconds
        models=self.load()
        proposals=[]
        try:
            for offset,s in sentences(text):
                if time.monotonic()>=deadline or len(proposals)>=3200:break
                lang=language(s)
                if lang:
                    proposals.extend(_records(s,offset,models,self.path/'parser',lang,include_grammar))
        finally:
            models.graph.parse.cache_clear()
        if proposals:
            rankable=[r for r in proposals if r.mode!='grammar' and (not practical or worth_scoring(r))]
            if style:
                from .meaning_style import eligible
                rankable=[r for r in rankable if eligible(r,models)]
            if practical:progress("Проверяю грамматику и порядок слов…")
            models.compare(rankable,deadline)
            queue=[r for r in rankable if shortlist(r)]
            queue.sort(key=lambda r:(r.mode!='strict',r.edit.cost*.25-r.fluency))
            queue=queue[:max_pairs]
            if minimum is not None and time.monotonic()<deadline:
                bound=upper_bound([*fixed,*(r.edit for r in queue)])
                if bound+5<minimum:
                    from .meaning_text import CannotWrite
                    raise CannotWrite(f"До проверки смысла найдено вариантов примерно на {_bits(math.floor(bound))}. "
                        f"После упаковки с проверкой нужно {_bits(minimum)}. "
                        "Добавьте текст или загрузите варианты от своей модели.")
            if practical:progress("Сравниваю варианты фраз в контексте…")
            models.conditional(queue,deadline)
        return proposals

    def fast_edits(self,text,deadline):
        for offset,s in sentences(text):
            if time.monotonic()>=deadline:
                break
            for r in grammar(s,offset,self.path/'parser',language(s)):
                # Some verbs have a very different passive reading. Commas
                # following a new relative clause can change its attachment.
                if r.edit.kind.endswith(('-passive','-active')):
                    continue
                if r.edit.kind.endswith('-relative-present') and ',' in s[r.edit.end-offset:]:
                    continue
                yield accept(r)
        if language(text)=='ru' and time.monotonic()<deadline:
            from .meaning_subject import subject_edits
            yield from subject_edits(text,model_dir=self.path/'parser')

    def hide(self,text,message,*,short=False,progress=_progress,preserve=()):
        from .meaning_syntax import parse_session
        from .meaning_native import hide_local, ready
        if ready(self.path) and language(text)=='ru':
            return hide_local(self,text,message,short=short,progress=progress,preserve=preserve)
        if preserve:
            from .meaning_text import CannotWrite
            raise CannotWrite("Вернуть отдельный оборот можно только в локальном русском редакторе.")
        if ready(self.path) and not (self.path/'tiny2').is_dir():
            from .meaning_text import CannotWrite
            raise CannotWrite("Локальная версия сейчас работает со связным русским текстом.")
        with parse_session():
            return self._hide(text,message,short=short,progress=progress)

    def _hide(self,text,message,*,short=False,progress=_progress):
        from .meaning_text import CannotWrite
        from .meaning_short import WIDTH,supported
        from .meaning_protocol import protected,choose
        if language(text) not in ('ru','en'):
            raise CannotWrite("Сейчас можно обработать связный текст на русском или английском языке.")
        if short and not supported(message):
            raise CannotWrite("Для этого режима введите одну русскую или латинскую букву либо цифру.")
        until=time.monotonic()+self.seconds
        need=WIDTH if short else width_for(message)
        progress("Ищу подходящие формулировки…")
        from .meaning_style import surface,contextual,guarded,conflict
        edits=surface(text,self.fast_edits(text,until))
        def secure(bank):
            return protected(text,message,bank)
        packet=guarded(text,edits,secure)
        if packet:return packet
        quick=encode(text,message,edits,protect=False) if edits else None
        if quick and conflict(text,quick):quick=None
        if quick:
            # When a compact record already fits, spend a bounded amount
            # of additional time looking for protection, not more changes.
            until=min(until,time.monotonic()+19)
        progress("Проверяю, какие ещё фразы можно изменить…")
        records=self.inspect(text,deadline=until,include_grammar=False,practical=True,
                             minimum=need,progress=progress,fixed=edits,style=True)
        models=self.load()
        try:
            edits.extend(contextual(text,records,models))
        finally:
            models.graph.parse.cache_clear()
        if not edits:
            if time.monotonic()>=until:
                raise CannotWrite("Не хватило времени на проверку. Текст оставлен без изменений.")
            raise CannotWrite("Не нашлось подходящих правок без заметного риска для смысла. Исходный текст сохранён.")
        progress("Подбираю сочетание правок и проверяю чтение…")
        packet=guarded(text,edits,secure)
        if packet:return packet
        packet=guarded(text,edits,lambda bank:choose(text,message,bank,short=short,compact=quick))
        if packet:return packet
        # S132 can preserve an entire user-visible span but release its
        # unchanged outer links. Try this only after all older successes.
        from .meaning_boundary import bound,plan
        cap=bound(text,edits)
        if cap+5>=need:
            def joined(bank):
                return (plan(text,message,bank,protect=True) or
                        plan(text,message,bank,protect=False))
            packet=guarded(text,edits,joined)
            if packet:return packet
        cap=max(cap,estimate(text,edits))
        if cap<need:
            suffix=(" Добавьте текст или загрузите варианты от своей модели." if len(message)==1
                    else " Сократите сообщение, добавьте текст или загрузите варианты от своей модели.")
            if not short and supported(message) and cap>=WIDTH-1:
                suffix=" Можно попробовать режим «1 знак» с менее строгой проверкой."
            info="Оценка за отведённое время" if time.monotonic()>=until else "Оценка ёмкости после отбора правок"
            raise CannotWrite(f"Сообщение не поместилось. {info} — {_bits(math.floor(cap))}. "
                f"С упаковкой и проверкой нужно {_bits(need)}."+suffix)
        raise CannotWrite("Не получилось надёжно записать это сообщение. Добавьте текст или сократите сообщение.")
