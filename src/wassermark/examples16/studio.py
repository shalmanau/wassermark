"""Short marked school examples. Public routing always precedes book access.

Suitable inputs are explanations rendered for these two tasks, not arbitrary
existing documents. A correctable ID error is not proof of a factual error
or of its position. The false-acceptance guarantee concerns an independent
random relabeling, not a publicly known seed.
"""

from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
import math
from threading import Lock

import numpy as np

from . import answer, code, geo_answer, typed


CHEMISTRY, GEOGRAPHY = "chemistry", "geography"
PROFILES = (CHEMISTRY, GEOGRAPHY)
MAX_CHARS = 16_000


@dataclass(frozen=True)
class Name:
    id: int
    ru: str
    en: str


@dataclass(frozen=True)
class Plan:
    profile: str
    values: frozenset[int]
    price: Fraction


@dataclass(frozen=True)
class Result:
    profile: str
    raw: bytes | None
    price: Fraction
    missing: Name | None
    extra: Name | None
    text: str


def _name(profile, items):
    if not items:
        return None
    if len(items)!=1:
        raise AssertionError("Only one corrected ID per direction")
    i=next(iter(items))
    if profile==CHEMISTRY:
        return Name(i,answer.RU[i],answer.EN[i])
    return Name(i,geo_answer.LABELS["ru"][i],geo_answer.LABELS["en"][i])


def _table(geo):
    """Saturate counts at 65535. Only ranks 0…65115 are needed.

    min(C,a+b) = min(C,min(C,a)+min(C,b)). Truncation does not affect a
    single assigned rank or the test that a larger rank is unassigned.
    """
    assert max(code.SHORT.values())<=65535
    sizes=(4,4,2) if geo else (7,2)
    a=np.zeros((code.G+1,*sizes,code.P,code.P),dtype=np.uint16)
    a[(code.G,)+(0,)*(len(sizes)+2)]=1
    for i in range(code.G-1,-1,-1):
        a[i]=a[i+1]
        for j,option in enumerate(code.OPTIONS[i][1:]):
            axis=(j if geo else int(j==2))+1
            to=[i]+[slice(None)]*len(sizes)
            src=[i+1]+[slice(None)]*len(sizes)
            to[axis],src[axis]=slice(1,None),slice(None,-1)
            offset=sum(option),sum(x*x for x in option)%code.P
            extra=np.roll(a[tuple(src)],offset,(-2,-1))
            dst=a[tuple(to)]
            dst+=extra
            dst[dst<extra]=65535
    a.flags.writeable=False
    return a


class _Chem(code.Index):
    def __init__(self):
        self.lo=_table(False)
        self.hi=None
        self.modes=code.SHORT


class _Geo(typed.Index):
    def __init__(self):
        self.table=_table(True)


@lru_cache(maxsize=2)
def _load(profile):
    idx=_Chem() if profile==CHEMISTRY else _Geo()
    if any(idx.total(k)<m for k,m in code.SHORT.items()):
        raise RuntimeError("Недостаточно проверенных рангов.")
    return idx


_LOCK=Lock()


def _index(profile):
    # lru_cache alone may initialize the same entry twice during concurrent
    # cold requests. Keys and answers never enter this process-wide cache.
    with _LOCK:
        return _load(profile)


def _cost(profile, values):
    if not 5<=len(values)<=9:
        return Fraction()
    if profile==CHEMISTRY:
        return code.price(*code.shape(values))
    return typed.price(typed.orbit(values))


class Examples:
    def __init__(self, seed: int, *, geography_seed: int | None=None):
        self._seeds={CHEMISTRY:seed,GEOGRAPHY:seed if geography_seed is None else geography_seed}
        if any(type(x) is not int for x in self._seeds.values()):
            raise ValueError("Для жеребьёвки требуется целое число.")

    @staticmethod
    def plan(text: str, profile: str | None=None) -> Plan | None:
        """All admissible ID shapes, selected without consulting either seed."""
        if profile is not None and profile not in PROFILES:
            raise ValueError("Неизвестный вид учебной задачи.")
        if not isinstance(text,str) or not text or len(text)>MAX_CHARS:
            return None
        found=[]
        for name in PROFILES:
            if profile is not None and name!=profile:
                continue
            parser=answer if name==CHEMISTRY else geo_answer
            values=parser.extract(text)
            price=_cost(name,values)
            if price:
                found.append(Plan(name,values,price))
        return found[0] if len(found)==1 else None

    @staticmethod
    def matches(text: str) -> bool:
        return Examples.plan(text) is not None

    def _book(self, profile):
        cls=code.Book if profile==CHEMISTRY else typed.Book
        return cls(_index(profile),self._seeds[profile])

    def detect(self, text: str, alpha=.001, profile: str | None=None) -> Result | None:
        if not math.isfinite(alpha) or not 0<=alpha<=1:
            raise ValueError("Уровень должен лежать в диапазоне от 0 до 1.")
        plan=self.plan(text,profile)
        if plan is None or plan.price>Fraction(str(alpha)):
            return None
        got=self._book(plan.profile).read(plan.values)
        if got is None:
            return None
        if plan.price!=got.price:
            raise AssertionError("Inconsistent public price")
        missing=_name(plan.profile,got.recovered-plan.values)
        extra=_name(plan.profile,plan.values-got.recovered)
        return Result(plan.profile,got.raw,got.price,missing,extra,text)

    def create(self, profile: str, raw: bytes | None, lang: str="ru") -> Result:
        if profile not in PROFILES:
            raise ValueError("Неизвестный вид учебной задачи.")
        if raw is not None and (not isinstance(raw,bytes) or not 1<=len(raw)<=2):
            raise ValueError("Допустимы только метка без данных, один байт или два байта.")
        if lang not in ("ru","en"):
            raise ValueError("Доступны русский и английский языки.")
        values=self._book(profile).write(raw)
        renderer=answer if profile==CHEMISTRY else geo_answer
        text=renderer.render(values,lang)
        if profile==GEOGRAPHY and lang=="en":
            text=text.replace("“","").replace("”","")
        got=self.detect(text)
        if (got is None or got.profile!=profile or got.raw!=raw
                or got.missing is not None or got.extra is not None):
            raise ValueError("Не получилось однозначно проверить ответ. Текст не выпущен.")
        return got
