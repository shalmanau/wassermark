"""S12r. One calibrated reader for a marker, raw bytes and alphabet indices.

The five unused tags never start a successful read. The sender chooses the
representation from the input type and alphabet before seeing the lattice.
No original text, payload length or choice metadata is used by the reader.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import log2

from .sentence_bytes import BytePrepared, ByteRead, SentenceBytes

RU = "абвгдеёжзийклмнопрстуфхцчшщъыьэюя"
EN = "abcdefghijklmnopqrstuvwxyz"
ALPHABETS = {9:(RU,4), 10:(EN,8)}
PROFILE = (30,37,45,52,59,66,73,81,89,51,67)
COUNTS = tuple(256**j for j in range(9)) + tuple(
    sum(len(a)**j for j in range(1,n+1)) for a,n in ALPHABETS.values()
)
INDEX_BITS = tuple((n-1).bit_length() for n in COUNTS)


def _word_index(value,tag):
    a,max_length = ALPHABETS[tag]
    if not 1 <= len(value) <= max_length:
        raise ValueError("outside alphabet block")
    rank = 0
    for ch in value:
        rank = len(a)*rank + a.index(ch) + 1
    return rank-1


def _word_at(index,tag):
    if not 0 <= index < COUNTS[tag]:
        raise ValueError("invalid alphabet index")
    alphabet,_ = ALPHABETS[tag]
    value = []
    pos = index+1
    while pos:
        pos,digit = divmod(pos-1,len(alphabet))
        value.append(alphabet[digit])
    return "".join(reversed(value))


def _family(value,data):
    if isinstance(value,str):
        for tag,(a,n) in ALPHABETS.items():
            if 1 <= len(value) <= n and all(ch in a for ch in value):
                return tag
    return len(data)


@dataclass(frozen=True)
class RateRead(ByteRead):
    """The data are always the original bytes. An alphabet index is not a raw integer."""
    family: int

    @property
    def representation(self):
        return {0:"marker",9:"russian",10:"english"}.get(self.family,"raw")

    @property
    def index_bits(self):
        return INDEX_BITS[self.family]

    @property
    def states(self):
        return COUNTS[self.family]

    @property
    def max_information_bits(self):
        return log2(self.states)

    @property
    def value(self):
        return super().value if self.family <= 8 else None


class RateSentenceBytes(SentenceBytes):
    """Use one profile in advance. The extra sync bit reduces competing reads."""
    tag_bits = 4
    counts = COUNTS
    mix_widths = INDEX_BITS

    def __init__(self,key: bytes,*,sync=False):
        super().__init__(key,alpha=.001,sync=sync,symbol_bits=8)

    def _widths(self):
        return tuple(v + 2*int(self.sync) for v in PROFILE)

    def _state(self,data,value):
        group = _family(value,data)
        if group in ALPHABETS:
            rank = _word_index(value,group)
        else:
            rank = int.from_bytes(data,"big")
        return (rank << self.tag_bits) | group

    def _hit(self,found,m):
        tag = found & self.family_mask
        rank = found >> self.tag_bits
        data = (_word_at(rank,tag).encode("utf-8") if tag in ALPHABETS
                else rank.to_bytes(tag,"big"))
        return RateRead(True,data,self.fee(m),"payload" if tag else "presence",tag)

    def prepare(self,parts):
        return RatePrepared(self,parts)


class RatePrepared(BytePrepared):
    """Access individual tags without iterating over their payloads."""

    def rank(self,bits):
        if type(bits) is not int or bits % 8 or not 0 <= bits <= 64:
            raise ValueError("expected length in bits of a raw payload")
        return self.family_rank(bits//8)

    def family_rank(self,tag):
        if type(tag) is not int or not 0 <= tag < len(COUNTS):
            raise ValueError("invalid family")
        return self.bases[self.reader.widths[tag]].rank

    def available(self,size):
        if type(size) is not int or not 0 <= size <= 8:
            raise ValueError("expected a raw byte count")
        return self.available_family(size)

    def available_family(self,tag):
        if type(tag) is not int or not 0 <= tag < len(COUNTS):
            raise ValueError("invalid family")
        return self._available(tag,0,COUNTS[tag])
