"""S50. Evidence in sets of lexical prefixes with one-edit lower bounds.

All text-dependent inputs use the same normalized words as the public reader.
There is no prompt, sample log, sentence index or message registry at detection.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from functools import lru_cache
import hashlib
import math
import struct

from .local_certificate import QWEN_SERIALIZED
from .word_heads import Certificate
from .word_tracks import tail
from .wordcode import MIN_WORDS, words

M = 1 << 52
K = 3
WEIGHTS = {"W": (4, 2, 1), "E": (1, 1, 1), "H": (1,)}
Feature = tuple[str, tuple[int, ...]]
Group = tuple[str, int]


def sample_key(key: bytes):
    """52-bit integer for an unambiguous (previous word, BPE prefix) pair."""
    if not isinstance(key,bytes) or len(key)!=32:
        raise ValueError("Expected 32 bytes")

    def get(feature: Feature) -> int:
        previous, path = feature
        if not (1 <= len(path) <= K and previous):
            raise ValueError("Bad lexical feature")
        header = struct.pack("<B"+"I"*len(path),len(path),*path)
        blob = header + previous.encode("utf-8")
        raw = hashlib.blake2b(blob,key=key,person=b"wm.lex.pivot1",digest_size=8).digest()
        return int.from_bytes(raw,"little") >> 12

    return get


def _at_least(a: int, b: int, scale: int, q: int) -> bool:
    # (a/b)^(1/scale) >= 1 - (7/8)^q. Both sides are nonnegative.
    return (a << (3*q*scale)) >= b * ((1 << (3*q))-7**q)**scale


def level(best: int, weight: int, scale: int) -> int:
    """Exact discretization of F=(best/M^scale)^(weight/scale).

    The float estimate only selects a starting point. The returned level and
    its successor are both checked using integers, even next to an endpoint.
    """
    base = M**scale
    if not 0 <= best < base or weight < scale or scale not in (1,4):
        raise ValueError("Bad group maximum or weight")
    if best == 0:
        return 0
    z = best/base
    if z > .5:
        log_z = math.log1p(-(base-best)/base)
    else:
        log_z = math.log(z)
    sf = -math.expm1(log_z*(weight/scale))
    estimate = max(0,int(-math.log(sf)/math.log(8/7)))
    a = best**weight
    b = 1 << (52*scale*weight)
    while estimate and not _at_least(a,b,scale,estimate):
        estimate -= 1
    while _at_least(a,b,scale,estimate+1):
        estimate += 1
    return estimate


def dilution(weights: tuple[int,...]) -> int:
    """Ceiling of log_base(8/7)(sum(weights)/head_weight)."""
    q = 0
    while weights[0]*8**q < sum(weights)*7**q:
        q += 1
    return q


def group_value(features, value, weights) -> int:
    scale = weights[0]
    best = total = 0
    for feature in features:
        depth = len(feature[1])
        if depth > len(weights):
            continue
        w = weights[depth-1]
        z = value(feature)
        if not isinstance(z,int) or not 0 <= z < M:
            raise ValueError("A feature requires an integer in [0,2^52)")
        power = scale//w
        best = max(best,z**power << (52*(scale-power)))
        total += w
    return level(best,total,scale) if total else 0


@dataclass(frozen=True)
class Edge:
    group: Group
    path: tuple[int,...]

    def features(self):
        return tuple((self.group[0],self.path[:i]) for i in range(1,len(self.path)+1))


class Lexicon:
    """Pinned normalization and isolated per-word tokenization for the reader."""

    def __init__(self,tok):
        if hashlib.sha256(tok.to_str().encode()).hexdigest()!=QWEN_SERIALIZED:
            raise ValueError("Use the pinned Qwen3 lexical tokenizer")
        self.tok = tok

    def path(self,term):
        ids = self.tok.encode(" "+term,add_special_tokens=False).ids
        if not ids:
            raise ValueError("Expected a nonempty lexical word")
        return tuple(ids[:K])

    def edges(self,text):
        terms = words(text)
        parts = {t:self.path(t) for t in dict.fromkeys(terms[1:])}
        return terms,[Edge((a,parts[b][0]),parts[b]) for a,b in zip(terms,terms[1:])]


class Table:
    """A fixed text, with multiplicity retained only for removing existing edges."""

    def __init__(self,terms,edges,weights,value):
        self.terms = terms
        self.edges = edges
        self.weights = weights
        self.lookup = lru_cache(maxsize=16384)(value)
        groups = defaultdict(Counter)
        for e in edges:
            groups[e.group].update(e.features())
        self.groups = dict(groups)
        self.scores = {g:self.score(set(fs)) for g,fs in groups.items()}
        self.n = len(groups)
        self.s = sum(self.scores.values())
        self.loss = dilution(weights)

    def score(self,fs):
        return group_value(fs,self.lookup,self.weights)

    def changed(self,remove,create=None):
        """Re-score only groups touched by the incident edges, no mutable update."""
        changed = defaultdict(Counter)
        for i in remove:
            e = self.edges[i]
            changed[e.group].subtract(e.features())
        if create:
            changed[create.group].update(create.features())
        n,s = self.n,self.s
        for g,delta in changed.items():
            previous = self.groups.get(g,Counter())
            nxt = previous+delta
            n += bool(nxt)-bool(previous)
            if set(nxt)!=set(previous):
                s = s+self.score(set(nxt))-self.scores.get(g,0)
        return n,s

    def clean(self):
        return tail(self.n,self.s) if len(self.terms)>=MIN_WORDS else 1.

    def changes(self):
        """Known partial edits, plus number of still unknown new edges."""
        m = len(self.terms)
        yield "ins",(self.n,self.s),1  # prepend or append
        for i in range(m):
            if i:
                yield "ins",self.changed([i-1]),2
            remove = list(range(max(0,i-1),min(m-1,i+1)))
            base = self.changed(remove)
            yield "sub",base,len(remove)
            if 0 < i < m-1:
                path = self.edges[i].path
                bridge = Edge((self.terms[i-1],path[0]),path)
                yield "del",self.changed(remove,bridge),0
            else:
                yield "del",base,0

    def certificate(self):
        m,n,s = len(self.terms),self.n,self.s
        clean = self.clean()
        if m < MIN_WORDS:
            return Certificate(m,n,s,clean,1.,1.,1.)
        bounds = {k:{n:s} for k in ("ins","del","sub")}
        for kind,(size,total),unknown in self.changes():
            # Each unknown edge either creates a group or slightly dilutes
            # an existing group. Keep only the lowest score per group count.
            for collisions in range(unknown+1):
                g = size+unknown-collisions
                least = max(0,total-collisions*self.loss)
                bounds[kind][g] = min(bounds[kind].get(g,least),least)

        def worst(kind):
            return max(tail(g,x) for g,x in bounds[kind].items())

        return Certificate(m,n,s,clean,worst("del") if m>MIN_WORDS else 1.,
                           worst("sub"),worst("ins"))


class Reader:
    def __init__(self,lexicon,key: bytes,*,mode="W"):
        if mode not in WEIGHTS:
            raise ValueError("Unknown observation rule")
        self.lexicon = lexicon
        self.value = sample_key(key)
        self.weights = WEIGHTS[mode]

    def table(self,text):
        terms,edges = self.lexicon.edges(text)
        return Table(terms,edges,self.weights,self.value)

    def detect(self,text):
        return self.table(text).clean()

    def certify(self,text):
        return self.table(text).certificate()
