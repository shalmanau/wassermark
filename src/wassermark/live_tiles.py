"""Stateless bilingual drawings and walks. No text or message storage."""
from __future__ import annotations

import hashlib
from functools import cached_property
from itertools import count
from math import inf,nextafter

from .live_events import pack_payload, payload_fields
from .live_mark import MarkError
from .panel64 import adaptive, code, panel, tasks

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
    try:
        return adaptive.public(text)
    except code.Refusal:
        # A long run of ordinary numerals must not block other readers.
        return None


def _theme(text):
    # Only for displaying a diagram. Direction and shape use the exact same
    # code point, with no second trial or alternative ranking in the reader.
    hits=[text[h.start:h.end].casefold().replace("ё","е") for h in panel.find(text) if h.role==2]
    return "trail" if sum(x in _DIRECTIONS for x in hits)>len(hits)//2 else "panel"


def differences(observed,restored):
    """Report only positions and values justified by all shortest alignments."""
    changes=[]
    for role,info in enumerate(adaptive.differences(observed,restored)):
        if not info["distance"]:
            continue
        paths=info["alternatives"]
        if info["uncertain"] and info["distance"]>1:
            # Several shortest alignments can even disagree on the order of
            # the restored colours. Never label an arbitrary location.
            changes.append(dict(role=role,op="gaps",positions=[],ways=info["ways"],
                                missing=len(observed[role])<len(restored[role]),
                                count=info["distance"]))
            continue
        for n,edit in enumerate(paths[0]):
            op={"replace":"replace","missing":"supply","extra":"remove"}[edit["kind"]]
            index="observed_at" if op=="remove" else "expected_at"
            positions=sorted({path[n][index]-1 for path in paths})
            changes.append(dict(role=role,op=op,positions=positions,
                                before=edit["observed"],after=edit["expected"]))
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

    def detect(self,text,*,demo=False,plan=None):
        if not isinstance(text,str) or len(text)>16000:
            raise MarkError("Для рисунка или маршрута вставьте до 16 000 символов.")
        fail=dict(channel="tiles",detected=False,p=1.,nominal=LEVEL,demo=demo,
                  profile="tiles",corrections=[],**payload_fields(None))
        if plan is None:
            plan=extract(text)
        if plan is None or not plan.price or plan.price>LEVEL:
            return fail
        book=self.public if demo else self.local
        try:
            raw=plan.read(book)
            clean=book.write(raw)
            changes=differences(plan.tapes,clean)
        except code.Refusal:
            return fail
        profile=_theme(text)
        steps=[(n+2,c,k) for n,c,k in zip(*clean,strict=True)]
        return dict(channel="tiles",profile=profile,detected=True,
                    p=nextafter(float(plan.price),inf),nominal=LEVEL,demo=demo,
                    steps=steps,answer=tasks.answer(clean,"tiles" if profile=="panel" else "trail"),
                    corrections=changes,**payload_fields(raw))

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
