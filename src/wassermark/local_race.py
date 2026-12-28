"""Word-only P8d reader. A repeated BPE context gets a fresh row each time."""
from __future__ import annotations

from collections import Counter
import hashlib
import math
import struct

from scipy.special import gammaincc

from .projected_race import ProjectedRace
from .wordcode import MIN_WORDS, words

# Qwen ordinary IDs only. Neither special tokens nor any unused vocabulary
# entries are employed as the start-of-answer marker.
VOCAB = 151643
BOS = -1
VERSION = 1


class LocalRace(ProjectedRace):
    """The row before a symbol is (previous ID, earlier occurrences of that ID)."""
    version = VERSION

    @staticmethod
    def address(base):
        if not len(base):
            return BOS, 0
        previous = int(base[-1])
        if not 0 <= previous < VOCAB:
            raise ValueError('ordinary lexical ID expected')
        return previous, sum(int(x) == previous for x in base)-1

    @staticmethod
    def addresses(ids):
        """One row per observed ID, with no row appended beyond the string."""
        result = []
        counts = Counter()
        current = (BOS, 0)
        for token in ids:
            token = int(token)
            if not 0 <= token < VOCAB:
                raise ValueError('ordinary lexical ID expected')
            result.append(current)
            current = (token, counts[token])
            counts[token] += 1
        return result

    def uniform(self, address, token_id):
        previous, count = address
        if not (0 <= token_id < VOCAB and 0 <= count < 2**32 and
                (0 <= previous < VOCAB or (previous == BOS and count == 0))):
            raise ValueError('invalid P8d address')
        data = struct.pack('<IiII', VERSION, previous, count, token_id)
        raw = hashlib.blake2b(data, key=self.key, person=b'wm.local', digest_size=8).digest()
        return ((int.from_bytes(raw, 'little') >> 12)+.5) * 2.**-52

    def matches(self, ids, seen):
        return sum(seen.get(a) == v for a, v in zip(self.addresses(ids), ids, strict=True))

    def detect(self, text):
        ids = self.ids(text)
        count = len(words(text))
        n = len(ids)
        u = [self.uniform(a, v) for a, v in zip(self.addresses(ids), ids, strict=True)]
        s0 = -math.fsum(math.log(t) for t in u)
        s1 = -math.fsum(math.log1p(-t) for t in u)
        p = min(1., 2*float(gammaincc(n, max(s0, s1)))) if n and count >= MIN_WORDS else 1.
        return dict(count=count, units=n, p=p, guess=int(s1 > s0), s0=s0, s1=s1)
