"""Two fixed public lessons. Only the set of example names carries data."""
from __future__ import annotations

from dataclasses import asdict
import hashlib
from math import inf,nextafter

from .examples16 import answer,geo_answer
from .examples16.studio import Examples,PROFILES
from .live_events import pack_payload, payload_fields
from .live_mark import MarkError

LEVEL=.001


def _seed(key,profile):
    if not isinstance(key,bytes) or not key or len(key)>64:
        raise ValueError("Invalid local key")
    secret=hashlib.blake2b(profile.encode("ascii"),key=key,
                           person=b"wm.examples.v1",digest_size=32).digest()
    return int.from_bytes(secret,"big")


def _fields(result,demo):
    if result is None:
        return dict(channel="lesson",profile="lesson",detected=False,demo=demo,
                    p=1.,nominal=LEVEL,missing=None,extra=None,**payload_fields(None))
    return dict(channel="lesson",profile=result.profile,detected=True,demo=demo,
                p=nextafter(float(result.price),inf),nominal=LEVEL,
                missing=asdict(result.missing) if result.missing else None,
                extra=asdict(result.extra) if result.extra else None,
                **payload_fields(result.raw))


def _try_omission(result,reader):
    """Offer one deletion in a *copy* only. Never change the actual answer."""
    lookup=answer if result.profile=="chemistry" else geo_answer
    text=result.text
    for hit in answer.WORDS.finditer(text):
        if not lookup.extract(hit[0]):
            continue
        copy=text[:hit.start()]+text[hit.end():]
        observation=reader.detect(copy)
        if (observation and observation.profile==result.profile and
                observation.raw==result.raw and observation.missing and not observation.extra):
            return dict(text=copy,before=hit[0])
    return None


class Lessons:
    def __init__(self,key):
        self.local=Examples(_seed(key,"chemistry"),geography_seed=_seed(key,"geography"))
        self.demo=Examples(2039,geography_seed=2039)

    def detect(self,text,*,demo=False):
        if not isinstance(text,str) or len(text)>16_000:
            raise MarkError("Для учебного примера вставьте до 16 000 символов.")
        return _fields((self.demo if demo else self.local).detect(text),demo)

    def create(self,request):
        if request.source:
            raise MarkError("Учебный пример составляется заново. Для своего абзаца выберите «Свой текст».")
        if request.profile not in PROFILES or request.lang not in ("ru","en"):
            raise MarkError("Выберите химию или географию на русском или английском.")
        data=pack_payload(request.format,request.value,max_bits=16)
        reader=self.demo if request.demo else self.local
        try:
            result=reader.create(request.profile,data,request.lang)
        except ValueError as exc:
            raise MarkError("Не удалось однозначно восстановить сообщение. Текст не выдан.") from exc
        return dict(_fields(result,request.demo),text=result.text,change=_try_omission(result,reader))
