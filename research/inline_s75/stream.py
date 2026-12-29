"""One stream of visible words; one preassigned price schedule per reading."""
from __future__ import annotations

from dataclasses import dataclass
from itertools import pairwise
from string import ascii_lowercase

from wassermark.wordcode import words
from .reader import demo_shift, label


LAT = tuple(ascii_lowercase)
CYR = tuple("абвгдеёжзийклмнопрстуфхцчшщъыьэюя")
DOUBLE = tuple(x+y for x in LAT for y in LAT)
ONLY = ("mark",)
RAW = tuple(range(256))


@dataclass(frozen=True)
class Profile:
    name: str
    groups: tuple

    @property
    def width(self):
        return sum(len(items)*mult for items,mult in self.groups)

    @property
    def p(self):
        return self.width*100

    def values(self):
        for items,_ in self.groups:
            yield from items

    def interval(self,wanted):
        at = 0
        for items,mult in self.groups:
            if wanted in items:
                lo = at+mult*items.index(wanted)
                return range(lo,lo+mult)
            at += mult*len(items)
        raise ValueError("not a message in the chosen profile")

    def decode(self,rank,z):
        x = (rank+z)%self.p
        for items,mult in self.groups:
            if x<len(items)*mult:
                return items[x//mult]
            x -= len(items)*mult
        return None


PRIMARY = Profile("all",((ONLY,1),(LAT,1),(CYR,1),(DOUBLE,1)))
SHORT = Profile("short",((ONLY,64),(LAT,8),(CYR,8),(DOUBLE,1)))
PROFILES = (PRIMARY,SHORT,*(Profile(name,((a,1),)) for name,a in (
    ("only",ONLY),("latin",LAT),("russian",CYR),("bytes",RAW),("pair",DOUBLE))))


class Stream:
    """A temporary label cache, never persisted. The alphabet contains no whitespace."""
    def __init__(self,seed):
        self.seed = seed
        self.cache = {}

    def token(self,t):
        if t not in self.cache:
            self.cache[t] = label(self.seed,"word",t)
        return self.cache[t]

    def edge(self,a,b):
        if not a or not b:
            return 0
        t = a,b
        if t not in self.cache:
            self.cache[t] = label(self.seed,"pair",a,b)
        return self.cache[t]

    def score(self,seq):
        return sum(self.token(t) for t in seq)+sum(self.edge(x,y) for x,y in pairwise(seq))

    def insertion(self,seq,i,d):
        a,b = (seq[i-1] if i>0 else None),(seq[i] if i<len(seq) else None)
        return self.token(d)+self.edge(a,d)+self.edge(d,b)-self.edge(a,b)

    def removal(self,seq,i):
        a,b = (seq[i-1] if i>0 else None),(seq[i+1] if i+1<len(seq) else None)
        d = seq[i]
        return self.edge(a,b)-self.token(d)-self.edge(a,d)-self.edge(d,b)

    def substitution(self,seq,i,d):
        a,b = (seq[i-1] if i>0 else None),(seq[i+1] if i+1<len(seq) else None)
        return self.removal(seq,i)+self.token(d)+self.edge(a,d)+self.edge(d,b)-self.edge(a,b)


def donor(seq,i):
    x = seq[i%len(seq)]
    return next((seq[(i+k)%len(seq)] for k in range(1,len(seq)) if seq[(i+k)%len(seq)]!=x),x)


def read(text,seed,profile,shift):
    seq = words(text)
    if not seq:
        return None
    return profile.decode(Stream(seed).score(seq),shift)
