"""Stateless bilingual drawings and walks. No text or message storage."""
from __future__ import annotations

import hashlib
from functools import cached_property
from itertools import count
from math import inf,nextafter

from .live_events import pack_payload, payload_fields
from .live_mark import MarkError
from .panel64 import code, panel, tasks

LEVEL=.001
_LANGS=("ru","en")
_TRAIL=frozenset("север севера северу севере севером восток востока востоку востоке востоком "
                 "юг юга югу юге югом запад запада западу западе западом".split())
_DIRECTIONS=_TRAIL | {d+s for d in tasks.WIND for s in ("","ward","wards")}


def _book(key):
    # Independent domain for the live demonstration. The theorem concerns
    # a fresh uniform book. A persistent local key does not supply that claim.
    if not isinstance(key,bytes) or not key or len(key)>64:
        raise ValueError("Invalid local key")
    blocks=count()
    def read(n):
        seed=next(blocks).to_bytes(8,"big")
        return hashlib.blake2b(seed,key=key,person=b"wm.tiles.v1",digest_size=n).digest()
    return code.Book.draw(read)


def extract(text):
    if not isinstance(text,str) or len(text)>16000:
        return None
    return panel.extract(text)


def _theme(text):
    # Only for displaying a diagram. Direction and shape use the exact same
    # code point, with no second trial or alternative ranking in the reader.
    hits=[text[h.start:h.end].casefold().replace("ё","е") for h in panel.find(text) if h.role==2]
    return "trail" if sum(x in _DIRECTIONS for x in hits)>len(hits)//2 else "panel"


def differences(observed,restored):
    changes=[]
    for role,(seen,right) in enumerate(zip(observed,restored,strict=True)):
        if seen==right:
            continue
        if len(seen)==len(right):
            positions=[i for i,(l,r) in enumerate(zip(seen,right,strict=True)) if l!=r]
            if len(positions)!=1:
                raise MarkError("Нельзя восстановить исходное задание.")
            i=positions[0]
            changes.append(dict(role=role,op="replace",positions=[i],before=seen[i],after=right[i]))
        else:
            long,short=(seen,right) if len(seen)>len(right) else (right,seen)
            positions=[i for i in range(len(long)) if long[:i]+long[i+1:]==short]
            if not positions:
                raise MarkError("Не удалось однозначно исправить запись.")
            value=long[positions[0]]
            removal=len(seen)>len(right)
            changes.append(dict(role=role,op="remove" if removal else "supply",positions=positions,
                                before=value if removal else None,after=None if removal else value))
    return changes


def colour_change(text):
    """Offer one grammatical substitution for an unmodified generated example."""
    hits=[h for h in panel.find(text) if h.role==1]
    if len(hits)!=code.N:
        raise MarkError("Не удалось проверить палитру.")
    h=hits[6]
    before=text[h.start:h.end]
    for group in (tasks.RU_CASE,tasks.RU_GEN,tasks.RU_NOM,tasks.COLOURS):
        if before==group[h.symbol]:
            after=group[(h.symbol+1)%4]
            return dict(text=text[:h.start]+after+text[h.end:],before=before,after=after)
    raise MarkError("Не удалось подобрать слово.")


class Drawings:
    def __init__(self,key):
        self._key=key

    @cached_property
    def local(self):
        return _book(self._key)

    @cached_property
    def public(self):
        return code.Book.demo(2039)

    def detect(self,text,*,demo=False,tapes=None):
        if tapes is None:
            tapes=extract(text)
        if tapes is None:
            raise MarkError("Для рисунка или маршрута вставьте до 16 000 символов.")
        fail=dict(channel="tiles",detected=False,p=1.,nominal=LEVEL,demo=demo,
                  profile="tiles",corrections=[],**payload_fields(None))
        price=code.price(tapes)
        if not price or price>LEVEL:
            return fail
        book=self.public if demo else self.local
        try:
            raw=book.read(tapes)
            clean=book.write(raw)
        except code.Refusal:
            return fail
        profile=_theme(text)
        steps=[(n+2,c,k) for n,c,k in zip(*clean,strict=True)]
        return dict(channel="tiles",profile=profile,detected=True,
                    p=nextafter(float(price),inf),nominal=LEVEL,demo=demo,
                    steps=steps,answer=tasks.answer(clean,"tiles" if profile=="panel" else "trail"),
                    corrections=differences(tapes,clean),**payload_fields(raw))

    def create(self,request):
        if request.source:
            raise MarkError("Это задание составляется заново. Для готового абзаца выберите «Свой текст».")
        if request.lang not in _LANGS or request.profile not in ("panel","trail"):
            raise MarkError("Выберите рисунок или маршрут на русском или английском.")
        book=self.public if request.demo else self.local
        raw=pack_payload(request.format,request.value)
        try:
            text=(panel.issue(book,raw,request.lang) if request.profile=="panel" else
                  tasks.issue(book,raw,"trail",request.lang))
        except code.Refusal as exc:
            raise MarkError("Не удалось составить задание.") from exc
        change=colour_change(text)
        original=self.detect(text,demo=request.demo)
        altered=self.detect(change["text"],demo=request.demo)
        for out in (original,altered):
            if (not out["detected"] or out["profile"]!=request.profile or
                    out["hex"]!=payload_fields(raw)["hex"]):
                raise MarkError("Не удалось подтвердить запись до и после замены слова.")
        if original["corrections"] or len(altered["corrections"])!=1:
            raise MarkError("Не удалось проверить замену слова.")
        return dict(original,text=text,change=change)
