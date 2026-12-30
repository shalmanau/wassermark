"""Variable projection width for the agreed S97-Q direct English representation."""
from dataclasses import dataclass
from functools import lru_cache, reduce
import hashlib
from operator import xor

import numpy as np

from research.meaning_joint.codec import admissible, words
from .reader import Canonical

PROFILES = ((4,7),(7,7),(8,7),(7,11),(8,11))
MAX_WIDTH = max(a+b for a,b in PROFILES)


@lru_cache(maxsize=65536)
def label(token, seed):
    data = f's89|{seed}|{token}'.encode()
    return int.from_bytes(hashlib.blake2b(data,digest_size=8).digest(),'little') & ((1<<MAX_WIDTH)-1)


def signature(tokens,seed):
    return reduce(xor,(label(w,seed) for w in tokens),0)


@lru_cache(maxsize=64)
def offset(seed,width):
    return int(np.random.default_rng([seed,89]).integers(0,1<<width))


@dataclass(frozen=True)
class SymbolReader:
    canonical: Canonical
    seed: int
    bits: int
    check: int

    def __call__(self,text):
        form=self.canonical.form(text,'pivot')
        if not form:
            return None
        tokens=words(form)
        if not admissible(tokens):
            return None
        width=self.bits+self.check
        number=(signature(tokens,self.seed)^offset(self.seed,width))&((1<<width)-1)
        return number if number < 1<<self.bits else None
