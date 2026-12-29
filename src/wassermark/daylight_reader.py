"""R9: choose S29 or R8 on public text alone, before consulting any key."""
from dataclasses import dataclass,field
from functools import lru_cache
import math
from struct import Struct
from . import cities as c,event_extra
from .combined import LIMIT
from .event_reader import UniversalKey,UniversalReader,structured
from .joint_reader import JointCosts

FORMAT=b"R9.1\x00"
ORDER=Struct(">"+str(c.COUNT)+"H")

# Topic vocabulary selected from explanations of daylight and seasonal changes.
# There is no prescribed pair of words, order, formatting or punctuation.
_CUES="""
hemisphere hemispheres equator equatorial sun sunlight daylight sunlight
axis axial tilt tilted solstice solstices earth seasons seasonal june december
полушарие полушария полушарий полушариях полушарии полушарию полушариями
экватор экватора экватору экваторе солнце солнца солнцем солнцу солнечного
долгота продолжительность светового световой июня июне июнь декабре декабрь декабря
солнцестояния солнцестояние ось оси наклон наклона наклонена наклонено земной
halbkugel halbkugeln nordhalbkugel südhalbkugel äquator äquators sonne
sonnenschein tageslicht sonnenlicht tageslänge tageslängen erde erdachse neigung
geneigt erdachsenneigung jahreszeiten sommersonnenwende wintersonnenwende juni dezember
"""


def words(text):
    return frozenset(c.TOKENS.findall(c.normalize(text)))


_CANDIDATES = words(_CUES)


@lru_cache(maxsize=1)
def cues():
    rows=tuple((j,j,j) for j in range(event_extra.Q))+((None,None,None),)
    excluded=set(c.vocabulary()[1]) | set(event_extra.aliases())
    for lang in ("en","ru"):
        excluded.update(words(event_extra.render(rows,lang)))
    return _CANDIDATES-excluded


def _request(text,*,reserve=False):
    if not isinstance(text,str):
        raise TypeError("Provide plain text")
    vocabulary=words(text)
    # The validated set only removes words. Avoid loading all city aliases for
    # prose that cannot meet the two-distinct-cue requirement even before removal.
    if len(_CANDIDATES & vocabulary)<2:
        return None
    count=len(cues() & vocabulary)
    if count<2:
        return None
    lookup=c.vocabulary()[1]
    places=frozenset(lookup[s] for s in vocabulary if s in lookup)
    req=c.public(places)
    if req is not None and math.nextafter(req[2],math.inf)<=LIMIT:
        return places,req[2]
    if reserve and count>=8 and places:
        return places,0.
    return None


def daylight(text):
    return _request(text)


def reserve_request(text):
    """A zero fee means a public abstention, never a request for another method."""
    return _request(text,reserve=True)


@dataclass(frozen=True)
class DaylightKey(UniversalKey):
    cities:c.CityKey=field(repr=False)

    def __post_init__(self):
        super().__post_init__()
        if not isinstance(self.cities,c.CityKey):
            raise ValueError("An R9 key requires a place vocabulary")

    @classmethod
    def _join(cls,base,places):
        return cls(base.prose,base.editorial,base.order,base.examples,base.entities,base.events,places)

    @classmethod
    def demo(cls,seed):
        return cls._join(UniversalKey.demo(seed),c.CityKey.demo(seed))

    @classmethod
    def fresh(cls):
        return cls._join(UniversalKey.fresh(),c.CityKey.fresh())

    def to_bytes(self):
        return FORMAT+ORDER.pack(*self.cities.order)+super().to_bytes()

    @classmethod
    def from_bytes(cls,raw):
        if not isinstance(raw,bytes) or not raw.startswith(FORMAT) or len(raw)<len(FORMAT)+ORDER.size:
            raise ValueError("Invalid R9 key")
        buf=raw[len(FORMAT):]
        return cls._join(UniversalKey.from_bytes(buf[ORDER.size:]),c.CityKey(ORDER.unpack_from(buf)))


@dataclass(frozen=True)
class DaylightCosts(JointCosts):
    daylight:float

    @property
    def total(self):
        return math.nextafter(self.daylight,math.inf)


class DaylightReader(UniversalReader):
    def __init__(self,tokenizer,key,*,fast_scores=True):
        if not isinstance(key,DaylightKey):
            raise ValueError("Use an R9 key for daylight")
        super().__init__(tokenizer,key,fast_scores=fast_scores)
        self.cities=c.CityReader(key.cities)

    select=staticmethod(daylight)

    def evaluate(self,text):
        request=self.select(text)
        if request is None:
            return super().evaluate(text)
        places,cost=request
        if not cost:
            return structured(JointCosts(0.,0.,0.,0.))
        return structured(DaylightCosts(0.,0.,0.,0.,cost),self.cities.read(places,alpha=cost),"daylight")


class CautiousReader(DaylightReader):
    """R9b. Keep evidence for one replacement, abstain on some larger losses."""
    select=staticmethod(reserve_request)
