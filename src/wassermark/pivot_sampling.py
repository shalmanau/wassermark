"""S50. Canonical events at generation time, with residual exponential clocks."""
from __future__ import annotations

from collections import defaultdict
from functools import lru_cache
import math

import numpy as np

from .lexical_pivot import K, M, sample_key
from .projected_race import weighted_choice
from .projector import QwenProjector
from .word_track_race import TrackRace
from .wordcode import words


class Projection:
    """TrackRace labels are returned for replay of the S36 control only."""

    def __init__(self,tok):
        self.tok = tok
        self.track = TrackRace(tok,bytes(32))
        self.legacy = QwenProjector(self.track)

        @lru_cache(maxsize=16384)
        def pieces(term):
            return tuple(tok.encode(" "+term,add_special_tokens=False).ids)
        self.pieces = pieces

    def project(self,prefix,options):
        addr,codes = self.legacy(prefix,options)
        terms = words(self.tok.decode(prefix,skip_special_tokens=False))
        if not terms:
            return addr,codes,[None]*len(codes)
        current = self.pieces(terms[-1]) if len(terms)>1 else ()
        events = []
        for v in codes:
            if v is None:
                events.append(None)
            elif self.track.starts(v):
                events.append((terms[-1],(v,)))
            elif current and len(current)<K:
                events.append((terms[-2],current+(v,)))
            else:
                events.append(None)
        return addr,codes,events


def pools(events, prob, retired):
    """Collapse all realizations of one feature. None is the unkeyed pool."""
    if len(events)!=len(prob) or not len(prob):
        raise ValueError("Incompatible event and probability rows")
    groups = defaultdict(list)
    for i,(feature,weight) in enumerate(zip(events,prob,strict=True)):
        if not math.isfinite(weight) or weight<0:
            raise ValueError("Bad candidate probability")
        if weight:
            groups[None if feature in retired else feature].append(i)
    mass = {e:math.fsum(prob[i] for i in indices) for e,indices in groups.items()}
    if not mass:
        raise ValueError("Zero total probability")
    return groups,mass


class Clocks:
    """At most one keyed win per address. The background always uses fresh noise."""

    def __init__(self,key,rng,*,reuse=True):
        self.value = sample_key(key)
        self.rng = rng
        self.reuse = reuse
        self.residual = {}
        self.retired = set()
        self.wins = 0

    def draw(self,events,prob):
        groups,mass = pools(events,prob,self.retired)
        if len(groups)==1 and None in groups:
            return weighted_choice(prob,self.rng)
        times = {}
        for e,p in mass.items():
            if e is None:
                times[e] = self.rng.exponential()/p
            else:
                if e not in self.residual:
                    u = (self.value(e)+.5)/M
                    self.residual[e] = -math.log(u)
                times[e] = self.residual[e]/p
        winner = min(times,key=times.get)
        t = times[winner]
        for e,p in mass.items():
            if e is None:
                continue
            if e==winner or not self.reuse:
                self.retired.add(e)
                del self.residual[e]
            else:
                self.residual[e] = max(0.,self.residual[e]-p*t)
        self.wins += int(winner is not None)
        opts = groups[winner]
        return opts[0] if len(opts)==1 else opts[weighted_choice(np.asarray(prob)[opts],self.rng)]


class Writer:
    """Request-local state only. Use draw at every Fast reveal, in reveal order."""

    def __init__(self,tok,key,seed,*,reuse=True):
        self.project = Projection(tok)
        self.rng = np.random.default_rng(seed)
        self.clocks = Clocks(key,self.rng,reuse=reuse)
        self.off_prefix = 0

    def draw(self,prefix,options,prob):
        if prefix is None or any(int(t)>=self.project.legacy.vocab for t in prefix):
            self.off_prefix += 1
            return weighted_choice(prob,self.rng)
        events = self.project.project(prefix,options)[2]
        return self.clocks.draw(events,prob)
