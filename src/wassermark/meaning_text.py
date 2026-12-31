"""Blind records in prose, with optional protection against one edited sentence.

These are public error-detecting codes. There are no invisible characters,
message stores, cover-document identifiers or shared caches. Linguistic
generation and validation happen upstream. See research/meaning_lab/CHANNEL.md.
"""
from __future__ import annotations

from bisect import bisect_left
from dataclasses import dataclass
from hashlib import shake_128
from math import isfinite
import re
import unicodedata

from .meaning_frame import MAX_BYTES, deserialize, serialize

# This value is part of the public protocol. It does NOT encrypt anything.
SEED = b"wassermark.prose/transition-record.v2"
WORD_RE = re.compile(r"[^\W_]+", re.UNICODE)
END_RE = re.compile(r"[.!?…]")
WIDTH = 1024
CHECK = 11
BITS = 6
MASK = (1 << BITS) - 1


class CannotWrite(Exception):
    """Only predetermined, public explanations belong in this exception."""


@dataclass(frozen=True)
class Edit:
    """A complete, linguistically motivated span replacement, in Python offsets."""
    start: int
    end: int
    text: str
    cost: float = 1.0
    kind: str = "form"


@dataclass(frozen=True)
class Decoded:
    message: str
    protected: bool
    corrected: bool = False


@dataclass(frozen=True)
class Encoded:
    text: str
    edits: tuple[Edit, ...]
    protected: bool
    width: int


def _word(s):
    return unicodedata.normalize("NFC",s).casefold().replace("ё","е")


@dataclass(frozen=True)
class _Pieces:
    tokens: tuple[str, ...]
    starts: tuple[int, ...]
    ends: tuple[int, ...]
    groups: tuple[int, ...]
    n: int


def _pieces(s):
    words, starts, ends, groups = [], [], [], []
    g = 0
    for m in WORD_RE.finditer(s):
        if ends and END_RE.search(s,ends[-1],m.start()):
            g += 1
        groups.append(g)
        words.append(_word(m.group()))
        starts.append(m.start())
        ends.append(m.end())
    return _Pieces(tuple(words),tuple(starts),tuple(ends),tuple(groups),g+1 if words else 0)


def words(s: str):
    return tuple(_word(w) for w in WORD_RE.findall(s))


def _digest(key: bytes, s: bytes):
    return int.from_bytes(shake_128(key + b"\x00" + s).digest(WIDTH//8), "little")


def check_width(n: int, protected: bool):
    if not protected:
        return CHECK
    # Spheres have 1 + (2^BITS-1)n members. Use their exact ceiling.
    return CHECK + (MASK * n).bit_length()


def width_for(message: str, n: int = 0, protected: bool = False):
    return check_width(n,protected)+serialize(message)[1]


def _polynomial_product(a,b):
    v = 0
    while b:
        if b & 1:
            v ^= a
        b >>= 1
        a <<= 1
    return v


def _quotient(poly, divisor):
    """Polynomial division in F2[x]. Invalid error labels have no quotient."""
    if not divisor:
        return None
    q = 0
    while poly and poly.bit_length() >= divisor.bit_length():
        shift = poly.bit_length()-divisor.bit_length()
        q |= 1 << shift
        poly ^= divisor << shift
    return q if not poly else None


class _Profile:
    def __init__(self, p: _Pieces, protected: bool, key: bytes):
        self.p = p
        self.protected = protected
        self.key = key + (b"/sentence" if protected else b"/word")
        self.n = p.n if protected else 1
        self.check = check_width(self.n, protected)
        self.index_bits = (self.n-1).bit_length()
        self.label_bits = 2*BITS-1+self.index_bits if protected else 0
        self.columns = {}
        # The random offset is independent of the transition projection.
        self.offset = _digest(self.key,b"shift"+self.n.to_bytes(4,"little"))

    def _links(self, left, seq, right):
        x = 0
        for word in (*seq,right):
            x ^= _digest(self.key,b"link:"+left.encode()+b"\x00"+word.encode())
            left = word
        return x & MASK if self.protected else x

    def _symbol(self, i, v):
        if not self.protected:
            return v
        if not v:
            return 0
        # The low bits label each possible single-group difference uniquely.
        # All other bits are linear projections of the same symbol.
        label = v | (_polynomial_product(i,v)<<BITS)
        if i not in self.columns:
            self.columns[i] = tuple(_digest(self.key,b"column:"+i.to_bytes(4,"little")+bytes([j]))
                                    >> self.label_bits for j in range(BITS))
        z = 0
        for j,c in enumerate(self.columns[i]):
            if v & (1<<j):
                z ^= c
        return (z << self.label_bits) | label

    def value(self):
        value = self.offset
        p = self.p
        first = 0
        for i in range(self.n):
            last = (len(p.tokens) if i+1==self.n else bisect_left(p.groups,i+1,first))
            value ^= self._symbol(i,self._links("",p.tokens[first:last],""))
            first = last
        return value

    def _repair(self, value):
        label = value & ((1<<self.label_bits)-1)
        if not label:
            return value, False
        symbol = label & MASK
        idx = _quotient(label >> BITS,symbol)
        if idx is None or idx>=self.n:
            return None, False
        return value ^ self._symbol(idx,symbol), True

    def read(self):
        if self.protected and self.n*BITS < self.check+5:
            return None
        value = self.value()
        corrected = False
        if self.protected:
            value, corrected = self._repair(value)
        if value is None or (value & ((1<<self.check)-1)):
            return None
        value >>= self.check
        message = deserialize(value, WIDTH-self.check)
        if not message or not valid_message(message):
            return None
        _, size = serialize(message)
        if self.protected and size+self.check > self.n*BITS:
            return None
        return Decoded(message,self.protected,corrected)

    def delta(self, edit):
        p = self.p
        a = bisect_left(p.starts,edit.start)
        b = bisect_left(p.ends,edit.end)+1
        if b<=a or b>len(p.tokens) or edit.start!=p.starts[a] or edit.end!=p.ends[b-1]:
            return None
        # The compact reader is insensitive to boundaries. Only explicit
        # sentence fusion and splitting proposals may cross them. Both must
        # also change spoken words. Never project these onto one safe group.
        if (p.groups[a]!=p.groups[b-1] or END_RE.search(edit.text)) and (
                self.protected or edit.kind not in ('fusion-join','fusion-split')):
            return None
        replacement = words(edit.text)
        if not replacement or replacement==p.tokens[a:b]:
            return None
        i = p.groups[a] if self.protected else 0
        left = p.tokens[a-1] if a and (not self.protected or p.groups[a-1]==i) else ""
        right = p.tokens[b] if b<len(p.tokens) and (not self.protected or p.groups[b]==i) else ""
        x = self._links(left,p.tokens[a:b],right) ^ self._links(left,replacement,right)
        # Two different sentences have separate boundary symbols. The
        # compact profile has a shared link there and still needs the gap.
        end = b if self.protected and not right else b+1
        return a,end,self._symbol(i,x)


def valid_message(message):
    return (bool(message.strip()) and len(message.encode("utf8")) <= MAX_BYTES
            and all(c.isprintable() or c=="\n" for c in message))


def _decode(p,key):
    if not p.n:
        return None
    return _Profile(p,True,key).read() or _Profile(p,False,key).read()


def decode(text: str, *, key: bytes = SEED) -> Decoded | None:
    """No plaintext, alternatives, edit positions or source required."""
    return _decode(_pieces(text),key)


def apply(text, edits):
    parts = []
    end = 0
    for e in sorted(edits,key=lambda z:z.start):
        if not end<=e.start<e.end<=len(text):
            raise ValueError("invalid span or overlapping edits")
        parts.extend((text[end:e.start],e.text))
        end = e.end
    parts.append(text[end:])
    return "".join(parts)


def _options(p, profile, edits, width):
    from .meaning_select import Choice
    groups = {}
    for e in edits:
        if not (isfinite(e.cost) and e.cost>=0):
            continue
        v = profile.delta(e)
        if v is None:
            continue
        a,b,d = v
        d &= (1<<width)-1
        if not d:
            continue
        prev = groups.get((a,b,d))
        if not prev or e.cost<prev.cost:
            groups[a,b,d] = e
    return [Choice(a,b,d,e.cost) for (a,b,d),e in groups.items()], list(groups.values())


def estimate(text: str, edits, *, key: bytes = SEED):
    """Log2 number of selectable forms. An upper bound, not a writing guarantee."""
    from .meaning_select import capacity
    p = _pieces(text)
    opts,_ = _options(p,_Profile(p,False,key),edits,WIDTH)
    return capacity(opts)


def encode(text: str, message: str, edits, *, key: bytes = SEED,
           protect: bool | None = None) -> Encoded | None:
    """Choose edits and independently read the final string before releasing it."""
    from .meaning_select import capacity, select
    if not valid_message(message):
        return None
    p = _pieces(text)
    if not p.n:
        return None
    value,size = serialize(message)
    edits = tuple(edits)
    for safe in ((True,False) if protect is None else (protect,)):
        profile = _Profile(p,safe,key)
        width = profile.check+size
        if width>WIDTH or (safe and width>p.n*BITS):
            continue
        options,variants = _options(p,profile,edits,width)
        # Sparse covers sometimes fit this particular target below the
        # universal rate. Try bounded search near the cutoff and verify.
        if capacity(options)+5.0 < width:
            continue
        target = ((value<<profile.check) ^ profile.value()) & ((1<<width)-1)
        indices = select(options,target,width)
        if indices is None:
            continue
        chosen = tuple(sorted((variants[i] for i in indices),key=lambda e:e.start))
        result = apply(text,chosen)
        if decode(result,key=key) == Decoded(message,safe,False):
            return Encoded(result,chosen,safe,width)
    return None
