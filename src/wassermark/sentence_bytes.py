"""S12: one reader for the marker and all byte strings of lengths 1 to 8.

The sender combines independent, pre-approved changes to a text. Nothing
identifies the editorial choices on the receiver side. The default profile
corrects one sentence substitution. The separate sync profile certifies
one substitution, loss or insertion. See research/sentence_bytes/.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache, reduce
import hashlib
from operator import xor

import numpy as np

from .sentence_payload import SentencePrepared, segments
from .word_payload import BinaryBasis, _indices
from .wordcode import MIN_WORDS, words

KEY_BYTES = 44
FAMILIES = ((0,1), (2,), (4,3), (8,5,6,7))
WIDTH = (8,16,32,64)
COUNT = tuple(sum(1 << (8*s) for s in group) for group in FAMILIES)
CAP = 32


def _address(length):
    if type(length) is not int:
        raise ValueError("the byte length is an integer")
    for family, sizes in enumerate(FAMILIES):
        start = 0
        for size in sizes:
            if size == length:
                return family,start
            start += 1 << (8*size)
    raise ValueError("expected 1 to 8 bytes or the explicit marker")


def _bytes(value=None, bits=None):
    if value is None:
        if bits is not None and (type(bits) is not int or bits != 0):
            raise ValueError("provide a payload or omit the width for a marker")
        return b""
    if type(value) is int:
        if bits is None:
            bits = next((w for w in WIDTH if 0 <= value < (1 << w)), None)
        if type(bits) is not int or bits not in WIDTH or not 0 <= value < (1 << bits):
            raise ValueError("unsigned integer with 8, 16, 32 or 64 bits required")
        return value.to_bytes(bits//8,"big")
    if bits is not None or not isinstance(value,(bytes,str)):
        raise ValueError("use text or bytes without a numeric width")
    data = value.encode("utf-8") if isinstance(value,str) else value
    if not 1 <= len(data) <= 8:
        raise ValueError("expected 1 to 8 bytes, including any leading zeroes")
    return data


def _pack(data):
    group, start = _address(len(data))
    return ((start + int.from_bytes(data,"big")) << 2) | group


def _unpack(state):
    index = state >> 2
    for size in FAMILIES[state & 3]:
        if index < 1 << (8*size):
            return index.to_bytes(size,"big")
        index -= 1 << (8*size)
    raise ValueError("outside the valid index range")


@dataclass(frozen=True)
class ByteRead:
    detected: bool
    data: bytes | None
    p: float
    reason: str

    @property
    def bits(self):
        return 8*len(self.data or b"")

    @property
    def value(self):
        return int.from_bytes(self.data,"big") if self.data else None

    @property
    def utf8(self):
        if not self.data:
            return None
        try:
            return self.data.decode("utf-8")
        except UnicodeDecodeError:
            return None


@dataclass(frozen=True)
class ByteWritten:
    text: str
    rank: int
    required: int
    changed: tuple[int,...]
    cost: float
    attempts: int
    certified: bool


@lru_cache(maxsize=2)
def _field(bits):
    """Polynomial basis for the two systematic check symbols of a q-ary code."""
    q = 1 << bits
    poly = {5:37, 8:285}[bits]
    mul, div = [], []
    for a in range(q):
        row = [0]*q
        x = a
        for i in range(bits):
            for j in range(1 << i):
                row[(1 << i)+j] = row[j] ^ x
            x <<= 1
            if x & q:
                x ^= poly
        mul.append(tuple(row))
        inv = [0]*q
        if a:
            if len(set(row)) != q:
                raise ArithmeticError("invalid Reed-Solomon field")
            for j,value in enumerate(row):
                inv[value] = j
        div.append(tuple(inv))
    return tuple(mul),tuple(div)


def _low_rank(rows):
    """Largest d for which the low d-bit projection is onto."""
    pivots = {}
    for value in rows:
        while value:
            lead = value & -value
            if lead not in pivots:
                pivots[lead] = value
                break
            value ^= pivots[lead]
    width = 0
    while 1 << width in pivots:
        width += 1
    return width


def _interval(start, count):
    """Disjoint aligned binary blocks, including offset byte-length groups."""
    while count:
        size = 1 << (count.bit_length()-1)
        if start:
            size = min(size,start & -start)
        yield start,size.bit_length()-1
        start += size
        count -= size


@lru_cache(maxsize=8)
def _shapes(n):
    """Pairs of genuine and hypothetical one-sentence edits for a certificate."""
    if not 1 <= n <= CAP:
        raise ValueError("certification supports up to 32 source sentences")
    original = tuple(range(n))
    result = set()

    def add(seq, repair=None):
        uncertain = {min(i,CAP-1) for i,a in enumerate(seq) if a < 0}
        if repair is not None:
            uncertain.add(repair)
        known = tuple((a,min(i,CAP-1)) for i,a in enumerate(seq)
                      if a >= 0 and min(i,CAP-1) not in uncertain)
        assert len(uncertain) <= 2
        result.add((known,tuple(sorted(uncertain)),len(seq)))

    def align(seq):
        for j in range(min(len(seq),CAP)):
            add(seq,j)
        for j in range(min(len(seq)+1,CAP)):
            add(seq[:j] + (-1,) + seq[j:])
        for j in range(len(seq)):
            add(seq[:j] + seq[j+1:])

    for j in range(n):
        align(original[:j]+original[j+1:])
        align(original[:j]+(-1,)+original[j+1:])
    for j in range(n+1):
        align(original[:j]+(-1,)+original[j:])
    return tuple(sorted(result))


class SentenceBytes:
    """Preselect a profile and use the same one at both ends."""

    tag_bits = 2
    counts = COUNT
    mix_widths = WIDTH

    def _widths(self):
        self.extra = self.s+17+int(self.sync)-(3 if self.alpha == .01 else 0)
        return tuple(b+self.extra for b in WIDTH)

    def __init__(self, key: bytes, *, alpha=.001, sync=False, symbol_bits=8):
        if not isinstance(key,bytes) or len(key) != KEY_BYTES:
            raise ValueError(f"expected {KEY_BYTES} key bytes")
        if (type(sync) is not bool or type(symbol_bits) is not int
                or symbol_bits not in (5,8) or alpha not in (.001,.01)):
            raise ValueError("expected sync yes/no, alphabet 5/8 and alpha .001/.01")
        self.sync, self.alpha = sync, alpha
        self.s = symbol_bits
        self.q = 1 << self.s
        self.header = 2*self.s
        self.tag = (1 << self.header)-1
        self.widths = self._widths()
        self.long = max(self.widths)
        self.family_mask = (1 << self.tag_bits)-1
        if self.widths[0] != min(self.widths) or len(self.widths) > self.family_mask+1:
            raise ValueError("invalid width profile")
        for w,count in zip(self.widths,self.counts,strict=True):
            if w < self.header+self.tag_bits+(count-1).bit_length():
                raise ValueError("family index would be truncated")
        self._offset = int.from_bytes(key[32:],"little") % (1 << self.long)
        self._key = key[:32]
        self.mul, self.div = _field(self.s)
        self.rows = tuple(self._row(i) for i in range(CAP))
        self._color = lru_cache(maxsize=16384)(self._word)
        self._rank = lru_cache(maxsize=CAP+2)(self._rank_uncached)
        self._mass = sum(m/(1 << w) for m,w in zip(self.counts,self.widths,strict=True))
        self.false_alarm = self.fee(CAP+1)
        if self.false_alarm > alpha or self.long > 96:
            raise ArithmeticError("profile exceeds its budget")

    def _row(self, i):
        tail = [0]*self.q
        for bit in range(self.s):
            digest = hashlib.blake2b(bytes([i,bit]),key=self._key,digest_size=16,
                                     person=b"S12.tail").digest()
            x = int.from_bytes(digest,"little") % (1 << (self.long-self.header))
            for z in range(1 << bit):
                tail[(1 << bit)+z] = tail[z] ^ x
        return tuple(v << self.header | (self.mul[i][z] << self.s) | z
                     for z,v in enumerate(tail))

    def _word(self, word):
        digest = hashlib.blake2b(word.encode(),key=self._key,digest_size=8,
                                 person=b"S9.symbol").digest()
        return digest[0] & (self.q-1)

    def column(self, i, z):
        if i < 0 or not 0 <= z < self.q:
            raise ValueError("invalid sentence number or symbol")
        return self.rows[min(i,CAP-1) if self.sync else i % CAP][z]

    def _rank_uncached(self, n):
        if n <= 0:
            return 0
        g = min(n,CAP)
        if (g-int(self.sync))*self.s < self.widths[0]:
            return 0
        if self.sync:
            # At most the last class can have two or more representatives.
            omitted = range(g-int(n > CAP))
        else:
            omitted = (-1,)
        return min(_low_rank(self.rows[i][1 << j] for i in range(g) if i != missing
                             for j in range(self.s)) for missing in omitted)

    def rank_limit(self, n):
        return self._rank(max(0,min(n,CAP+1)))

    def fee(self, m):
        if m < 1:
            return 0.
        g = min(m,CAP)
        volume = 1+g*(self.q-1)
        if self.sync:
            gaps = 1+min(m+1,CAP)*(self.q-1)
            common = 1 if m < CAP else self.q
            volume += gaps-common+g-1
        return volume*self._mass

    def symbol(self, text):
        return reduce(xor,map(self._color,words(text)),0)

    def symbols(self, text):
        return tuple(reduce(xor,map(self._color,s),0) for s in segments(text))

    def observation(self, seq):
        return reduce(xor,(self.column(j,z) for j,z in enumerate(seq)),0)

    def _state(self, data, value):
        return _pack(data)

    def center(self, value=None, bits=None):
        state = self._state(_bytes(value,bits),value)
        width = self.widths[state & self.family_mask]
        return ((state << self.header) ^ self._offset) % (1 << width),width

    def _label(self, corrected, rank):
        """Decode a shifted observation after successful syndrome repair."""
        tag = (corrected >> self.header) & self.family_mask
        if tag >= len(self.widths):
            return -1
        width = self.widths[tag]
        if width > rank:
            return -1
        state = (corrected & ((1 << width)-1)) >> self.header
        return state if (state >> self.tag_bits) < self.counts[tag] else -1

    def _correct(self, shifted, n, hole=-1, extra=False):
        if shifted & self.tag:
            a = shifted & (self.q-1)
            if extra or not a:
                return -1
            b = (shifted >> self.s) & (self.q-1)
            i = self.div[a][b]
            if i >= min(n,CAP) or (hole >= 0 and i != hole):
                return -1
            shifted ^= self.rows[i][a]
        return self._label(shifted,self.rank_limit(n))

    def read(self, seq):
        seq = tuple(seq)
        if any(type(x) is not int or not 0 <= x < self.q for x in seq):
            raise ValueError("invalid symbol")
        m = len(seq)
        if not m or self.rank_limit(m+int(self.sync)) < self.widths[0]:
            return ByteRead(False,None,1.,"rank_or_length")
        start = self.observation(seq) ^ self._offset
        found = self._correct(start,m)
        if self.sync:
            # Try all positions of a zero placeholder for the missing symbol.
            v = start
            h = min(m+1,CAP)
            for i in range(h-1,-1,-1):
                if i < h-1:
                    z = seq[i]
                    v ^= self.rows[i][z] ^ self.rows[i+1][z]
                state = self._correct(v,m+1,hole=i)
                if state >= 0:
                    if found >= 0 and found != state:
                        return ByteRead(False,None,1.,"ambiguous")
                    found = state
            # Try deleting an extra symbol at each possible observed position.
            v = start ^ self.rows[min(m-1,CAP-1)][seq[-1]]
            for i in range(m-1,-1,-1):
                if i < m-1:
                    row = self.rows[min(i,CAP-1)]
                    v ^= row[seq[i]] ^ row[seq[i+1]]
                state = self._correct(v,m-1,extra=True)
                if state >= 0:
                    if found >= 0 and found != state:
                        return ByteRead(False,None,1.,"ambiguous")
                    found = state
        if found < 0:
            return ByteRead(False,None,1.,"outside")
        return self._hit(found,m)

    def _hit(self, found, m):
        data = _unpack(found)
        return ByteRead(True,data,self.fee(m),"payload" if data else "presence")

    def decode(self, text: str):
        if len(words(text)) < MIN_WORDS:
            return ByteRead(False,None,1.,"short")
        return self.read(self.symbols(text))

    def certify(self, seq, expected):
        """Universal test of all single edits, eliminating at most two unknown symbols."""
        if not self.sync:
            raise ValueError("the aligned profile uses automatic substitution correction")
        seq = tuple(seq)
        n = len(seq)
        if not 1 <= n <= CAP or any(type(z) is not int or not 0 <= z < self.q for z in seq):
            raise ValueError("invalid source symbols")
        if type(expected) is not int or expected < 0:
            raise ValueError("invalid payload index")
        raw = self.observation(seq) ^ self._offset
        if raw & self.tag or self._label(raw,self.rank_limit(n)) != expected:
            return False
        for known, missing, m in _shapes(n):
            rank = self.rank_limit(m)
            if rank < self.widths[0]:
                continue
            v = self._offset
            for i,j in known:
                v ^= self.rows[j][seq[i]]
            a = v & (self.q-1)
            b = (v >> self.s) & (self.q-1)
            if len(missing) == 2:
                i,j = missing
                z = self.div[i ^ j][b ^ self.mul[j][a]]
                v ^= self.rows[i][z] ^ self.rows[j][z ^ a]
            elif missing:
                i = missing[0]
                if self.mul[i][a] != b:
                    continue
                v ^= self.rows[i][a]
            elif a or b:
                continue
            state = self._label(v,rank)
            if state >= 0 and state != expected:
                return False
        return True

    def prepare(self, parts):
        return BytePrepared(self,parts)

    def encode(self, parts, value=None, *, bits=None, limit=32):
        return self.prepare(parts).encode(value,bits=bits,limit=limit)


def _mixed(basis, columns, width, message_bits):
    free = []
    for j,column in enumerate(columns):
        rest, selected = basis.reduce(column % (1 << width))
        if rest:
            raise ArithmeticError("inconsistent basis")
        x = selected ^ (1 << j)
        if x:
            free.append(x)
    rng = np.random.default_rng([541211, message_bits, len(free)])
    return tuple(reduce(xor,(x for x,c in zip(free,row,strict=True) if c),0)
                 for row in rng.integers(2,size=(31,len(free)),dtype=np.uint8))


class BytePrepared(SentencePrepared):
    """Solve the sender's systems and count messages, with no payload enumeration."""

    def _build_bases(self):
        self.bases = {}
        self.n = self._sentences
        order = sorted(range(len(self.parts)),key=lambda i:self.parts[i].cost)
        for w in self.reader.widths:
            low = (1 << w)-1
            basis = BinaryBasis()
            for j in order:
                basis.add(self.columns[j] & low,j)
            self.bases[w] = basis
        self._moves = {}

    def __init__(self, reader, parts):
        rows = tuple(parts)
        self._sentences = len(rows)
        if reader.sync and len(rows) > CAP:
            raise ValueError("the certified writer supports up to 32 sentences")
        super().__init__(reader,rows)

    def rank(self, bits):
        if type(bits) is not int or bits % 8:
            raise ValueError("expected a whole byte count")
        group,_ = _address(bits//8)
        return self.bases[self.reader.widths[group]].rank

    def available(self, size):
        """Count attainable payloads before length filtering and sync certification."""
        group,start = _address(size)
        return self._available(group,start,1 << (8*size))

    def _available(self, group, start, count):
        r = self.reader
        width = r.widths[group]
        if width > r.rank_limit(self.n):
            return 0
        basis = self.bases[width]
        total = 0
        for low, free in _interval(start,count):
            rhs = self.start ^ r._offset ^ (((low << r.tag_bits) | group) << r.header)
            extended = BinaryBasis()
            extended.pivots = dict(basis.pivots)
            for bit in range(free):
                extended.add(1 << (r.header+r.tag_bits+bit),len(self.columns)+bit)
            rest,_ = extended.reduce(rhs % (1 << width))
            if not rest:
                total += 1 << (free-(extended.rank-basis.rank))
        return total

    def solve(self, value=None, *, bits=None):
        target,width = self.reader.center(value,bits)
        if width > self.reader.rank_limit(self.n):
            return None
        rest,mask = self.bases[width].reduce(target ^ (self.start % (1 << width)))
        return None if rest else mask

    def encode(self, value=None, *, bits=None, limit=32):
        if type(limit) is not int or not 1 <= limit <= 32:
            raise ValueError("expected a budget from 1 to 32")
        data = _bytes(value,bits)
        r = self.reader
        state = r._state(data,value)
        group = state & r.family_mask
        width = r.widths[group]
        mask = self.solve(value,bits=bits)
        if mask is None:
            return None

        def cost(x):
            return sum(self.parts[i].cost for i in _indices(x))

        choices = [mask]
        if r.sync and limit > 1:
            if width not in self._moves:
                self._moves[width] = _mixed(self.bases[width],self.columns,width,r.mix_widths[group])
            variants = [mask ^ x for x in self._moves[width]]
            choices.extend(sorted(variants,key=cost)[:limit-1])
        for attempt,x in enumerate(choices,1):
            text = self.render(x)
            blocks = segments(text)
            if len(blocks) != self.n:
                raise ArithmeticError("rendering changed the sentence count")
            counts = list(map(len,blocks))
            if sum(counts) - max(counts) < MIN_WORDS:
                continue
            seq = tuple(reduce(xor,map(r._color,b),0) for b in blocks)
            if (r.observation(seq)^r._offset) % (1 << width) != state << r.header:
                raise ArithmeticError("rendering changed the selected symbols")
            if r.sync and not r.certify(seq,state):
                continue
            hit = r.read(seq)
            if not hit.detected or hit.data != data:
                raise ArithmeticError("failed self-check")
            return ByteWritten(text,self.bases[width].rank,width,tuple(_indices(x)),cost(x),
                               attempt,r.sync)
        return None
