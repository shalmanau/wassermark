"""One- and two-edit codes for marker-only, 8-bit and 16-bit text in a shared reader.

A sender needs independent, contextually acceptable alternatives. The receiver
only needs the words, the preselected profile, and the same key. This is a
statistical mark. It provides neither secrecy nor authentication.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache, reduce
import hashlib
from itertools import combinations
import math
from operator import xor
from typing import Sequence

from .wordcode import MIN_WORDS, words

PROFILES = {.01: (24, 33), .001: (27, 38)}
KEY_BYTES = 37
EXTENDED_KEY_BYTES = 39
# Short width, long width, BCH design radius, allowed correction radius.
EXTENDED = {'guard': (31, 41, 3, 2), 'two': (38, 49, 4, 4)}


def bit_masks(n: int, radius=2):
    """The supports of all binary errors of weight at most radius."""
    for r in range(radius+1):
        for positions in combinations(range(n), r):
            yield sum(1 << j for j in positions)


def _indices(mask: int):
    while mask:
        pivot = mask.bit_length() - 1
        yield pivot
        mask ^= 1 << pivot


class BinaryBasis:
    """Column elimination over GF(2). Track the source columns of each pivot."""
    def __init__(self):
        self.pivots = {}

    def reduce(self, value: int):
        selected = 0
        while value:
            row = self.pivots.get(value.bit_length() - 1)
            if row is None:
                break
            value ^= row[0]
            selected ^= row[1]
        return value, selected

    def add(self, value: int, index: int):
        rest, selected = self.reduce(value)
        if not rest:
            return False
        self.pivots[rest.bit_length()-1] = (rest, selected ^ (1 << index))
        return True

    @property
    def rank(self):
        return len(self.pivots)


def _column(x: int, m: int, t: int = 2):
    """Binary BCH check column (x,x^3,...,x^(2t-1)) in a polynomial basis."""
    poly = {5: 0b100101, 6: 0b1000011}[m]

    def product(a, b):
        out = 0
        while b:
            if b & 1:
                out ^= a
            b >>= 1
            a <<= 1
            if a >> m:
                a ^= poly
        return out
    square = product(x, x)
    current = x
    out = 0
    for i in range(t):
        out |= current << (m*i)
        current = product(current, square)
    return out


class ShortBCH:
    """Systematic shortening of a binary BCH code of design distance 2t+1.

    Only the requested data indices are assigned. Unused data bits are zero.
    Decode once by syndrome. Do not iterate over the payload space.
    """
    def __init__(self, n: int, count: int, t=2):
        if not (1 <= n <= 63 and 1 <= count <= 2**n and t in (2, 3, 4)):
            raise ValueError('bad code parameters')
        self.n, self.count = n, count
        m = 5 if n <= 31 else 6
        self.check = tuple(_column(j+1, m, t) for j in range(n))
        basis = BinaryBasis()
        data = []
        columns = []
        for j, c in enumerate(self.check):
            rest, parity = basis.reduce(c)
            if rest:
                basis.add(c, j)
            else:
                data.append(j)
                columns.append((1 << j) ^ parity)
        if (1 << len(data)) < count:
            raise ValueError('insufficient code dimension')
        self.data = tuple(data)
        self.columns = tuple(columns)
        self.repair = {}
        for mask in bit_masks(n, t):
            syndrome = self.syndrome(mask)
            if syndrome in self.repair:
                raise ArithmeticError('ambiguous error syndrome')
            self.repair[syndrome] = mask

    def syndrome(self, mask):
        return reduce(xor, (self.check[j] for j in _indices(mask)), 0)

    def encode(self, index):
        if type(index) is not int or not 0 <= index < self.count:
            raise ValueError('unassigned message index')
        return reduce(xor, (self.columns[j] for j in _indices(index)), 0)

    def decode(self, value):
        if type(value) is not int or not 0 <= value < (1 << self.n):
            raise ValueError('invalid codeword')
        error = self.repair.get(self.syndrome(value))
        if error is None:
            return None
        corrected = value ^ error
        index = sum(((corrected >> j) & 1) << i for i, j in enumerate(self.data))
        if index >= self.count:
            return None
        return index, error.bit_count()


@lru_cache(maxsize=12)
def _shared_code(n, count, t):
    # The look-up tables contain no word hashes, key data or observations.
    return ShortBCH(n, count, t)


@dataclass(frozen=True)
class Read:
    detected: bool
    value: int | None
    bits: int
    p: float
    distance: int | None
    reason: str


@dataclass(frozen=True)
class Pair:
    """Two interchangeable strings, with optional cost for changing the first."""
    first: str
    other: str
    cost: float = 1.

    def __post_init__(self):
        if not isinstance(self.first, str) or not isinstance(self.other, str):
            raise TypeError('expected two strings')
        if not math.isfinite(self.cost) or self.cost < 0:
            raise ValueError('bad cost')


@dataclass(frozen=True)
class Written:
    text: str
    rank: int
    required: int
    changed: tuple[int, ...]
    cost: float


def _message(value, bits):
    if value is None:
        if bits not in (0, None):
            raise ValueError('no-data marker has width zero')
        return 0, 0
    if bits is None:
        bits = 8 if type(value) is int and value < 256 else 16
    if (type(bits) is not int or bits not in (8, 16) or type(value) is not int
            or not 0 <= value < (1 << bits)):
        raise ValueError('expected an unsigned 8- or 16-bit integer')
    return bits, value + int(bits == 8)


class WordPayload:
    """Blind, order-free statistical reader. Keep alpha fixed across a study."""
    def __init__(self, key: bytes, *, alpha=.001, protection="one"):
        key_size = KEY_BYTES if protection == 'one' else EXTENDED_KEY_BYTES
        if not isinstance(key, bytes) or len(key) != key_size:
            raise ValueError(f'expected {key_size} key bytes including an independent offset')
        if alpha not in PROFILES:
            raise ValueError('choose profile .01 or .001 before use')
        self.alpha = alpha
        self.protection = protection
        if protection == 'one':
            self.short, self.long = PROFILES[alpha]
            self.t, self.radius = 2, 2
        elif protection in EXTENDED:
            self.short, self.long, self.t, self.radius = EXTENDED[protection]
        else:
            raise ValueError('unknown protection mode')
        self.header = 2*self.t+1
        self.tag = (1 << self.header)-1
        self.min_output = MIN_WORDS+(1 if protection == 'one' else 2)
        self._key = key[:32]
        self._offset = int.from_bytes(key[32:], 'little') & ((1 << self.long) - 1)
        self.byte = _shared_code(self.short-self.header, 257, self.t)
        self.pair = _shared_code(self.long-self.header, 65536, self.t)
        self._mass = tuple(sum(count*sum(math.comb(n, i) for i in range(r+1))/2**n
                               for count, n in [(257, self.short), (65536, self.long)])
                           for r in range(self.radius+1))
        if self._mass[-1] > alpha:
            raise ArithmeticError('profile exceeds stated false alarm budget')
        # A word table speeds up repeated queries. No document, message or
        # correspondence between strings and answers is kept.
        self._color = lru_cache(maxsize=16384)(self._word)

    @property
    def false_alarm(self):
        return self._mass[-1]

    def _word(self, word: str):
        digest = hashlib.blake2b(word.encode(), key=self._key, digest_size=8,
                                person=b'S7.words').digest()
        j = int.from_bytes(digest, 'little') % (self.long+1)
        return 1 << j if j < self.long else 0

    def vector(self, text: str):
        return reduce(xor, map(self._color, words(text)), 0)

    def center(self, value=None, bits=None):
        """Return the target unshifted word vector and its active width."""
        bits, index = _message(value, bits)
        if bits == 16:
            code = (self.pair.encode(index) << self.header) | self.tag
            return code ^ self._offset, self.long
        code = self.byte.encode(index) << self.header
        return (code ^ self._offset) & ((1 << self.short)-1), self.short

    def read_vector(self, value):
        if type(value) is not int or not 0 <= value < (1 << self.long):
            raise ValueError('bad observation')
        shifted = value ^ self._offset
        count = (shifted & self.tag).bit_count()
        if count <= self.t:
            point = (shifted & ((1 << self.short)-1)) >> self.header
            answer = self.byte.decode(point)
            cost = count
            long = False
        else:
            answer = self.pair.decode(shifted >> self.header)
            cost = self.header - count
            long = True
        if answer is None or answer[1] + cost > self.radius:
            return Read(False, None, 0, 1., None, 'outside')
        index, errors = answer
        distance = errors + cost
        p = self._mass[distance]
        if long:
            return Read(True, index, 16, p, distance, 'payload')
        if index == 0:
            return Read(True, None, 0, p, distance, 'presence')
        return Read(True, index-1, 8, p, distance, 'payload')

    def decode(self, text: str):
        tokens = words(text)
        if len(tokens) < MIN_WORDS:
            return Read(False, None, 0, 1., None, 'short')
        return self.read_vector(reduce(xor, map(self._color, tokens), 0))

    def prepare(self, parts: Sequence[Pair | str]):
        return Prepared(self, parts)

    def encode(self, parts: Sequence[Pair | str], value=None, *, bits=None):
        return self.prepare(parts).encode(value, bits=bits)


class Prepared:
    """A fixed lattice of independent editorial choices, only on the sender."""
    def __init__(self, reader: WordPayload, parts: Sequence[Pair | str]):
        if isinstance(parts, (str, bytes)):
            raise TypeError('use a sequence of strings or pairs')
        self.parts = tuple(p if isinstance(p, Pair) else Pair(p, p) for p in parts)
        self.reader = reader
        self.start = reduce(xor, (reader.vector(p.first) for p in self.parts), 0)
        self.columns = tuple(reader.vector(p.first) ^ reader.vector(p.other) for p in self.parts)
        self._build_bases()

    def _build_bases(self):
        reader = self.reader
        self.bases = {}
        for width in (reader.short, reader.long):
            active = (1 << width)-1
            base = BinaryBasis()
            # Greedy minimum-weight independent basis. This is not a
            # minimum-cost solution of the final affine system.
            for j in sorted(range(len(self.parts)), key=lambda k: self.parts[k].cost):
                base.add(self.columns[j] & active, j)
            self.bases[width] = base

    def rank(self, bits):
        if bits not in (0, 8, 16):
            raise ValueError('invalid payload size')
        return self.bases[self.reader.long if bits == 16 else self.reader.short].rank

    def solve(self, value=None, *, bits=None):
        point, width = self.reader.center(value, bits)
        rest, choices = self.bases[width].reduce((point ^ self.start) & ((1 << width)-1))
        return None if rest else choices

    def render(self, choices: int):
        if type(choices) is not int or not 0 <= choices < (1 << len(self.parts)):
            raise ValueError('bad choice mask')
        pieces = [(p.other if choices >> i & 1 else p.first).strip()
                  for i, p in enumerate(self.parts)]
        return ' '.join(s for s in pieces if s)

    def encode(self, value=None, *, bits=None):
        bits, _ = _message(value, bits)
        mask = self.solve(value, bits=bits)
        if mask is None:
            return None
        text = self.render(mask)
        if len(words(text)) < self.reader.min_output:
            return None
        answer = self.reader.decode(text)
        if (not answer.detected or answer.bits != bits or answer.value != value
                or answer.distance != 0):
            raise ArithmeticError('inconsistent editorial lattice')
        changed = tuple(sorted(_indices(mask)))
        width = self.reader.long if bits == 16 else self.reader.short
        return Written(text, self.rank(bits), width, changed, sum(self.parts[j].cost for j in changed))
