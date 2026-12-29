"""Experimental S46-J writer. Threshold depends only on the already emitted prefix."""

from __future__ import annotations

from fractions import Fraction as F
import math
from random import Random

import numpy as np

from wassermark.projected_race import compete, weighted_choice
from wassermark.projector import QwenProjector
from wassermark.word_tracks import M, TrackReader
from wassermark.wordcode import words
from .joint import exact_plan
from .joint_replay import beta, cutoff, required
from .trace import PAD


def categorical(weights,rng):
    """Integer draw from nonnegative rational masses, with no float cutoff."""
    denominator = math.lcm(*(x.denominator for x in weights))
    masses = [x.numerator*(denominator//x.denominator) for x in weights]
    cursor = rng.randrange(sum(masses))
    for j,w in enumerate(masses):
        cursor -= w
        if cursor<0:
            return j
    raise ArithmeticError("invalid input mass")


def controlled(prob,codes,address,race,used,d,rng,*,heads_only):
    """Called only for a fresh address. Ordinary rows are handled by S36."""
    if address in used:
        raise ValueError("the adaptive query needs fresh cells")
    p = tuple(F(float(x)) for x in prob)
    if len(codes)!=len(p) or min(p)<0 or not sum(p):
        raise ValueError("invalid projected probabilities")
    by_id = {}
    for i,c in enumerate(codes):
        if c is not None and p[i]>0:
            by_id.setdefault(c,[]).append(i)
    j = categorical(p,rng)
    if codes[j] is None or len(by_id)<2:
        return j
    used.add(address)
    tokens = list(by_id)
    q = [sum(p[j] for j in by_id[t]) for t in tokens]
    flag = [race.starts(t) or not heads_only for t in tokens]
    target = beta(d)
    if not 0<target<1:
        raise ValueError("control does not modify certain events")
    plan = exact_plan(q,target,flag)
    lower = int(target*M)
    passes = [int(race.uniform(address,t)*M)>=lower for t in tokens]
    token = tokens[plan.choose(passes,rng)]
    group = by_id[token]
    return group[categorical([p[i] for i in group],rng)]


class JointWriter:
    """One trajectory with the original TrackRace. Call choose at each final revelation."""
    def __init__(self,race,seed,*,alpha=.01,heads_only=True):
        if alpha not in (.01,.001):
            raise ValueError("invalid profile")
        self.race = race
        self.reader = TrackReader(race,mode="rim1")
        self.project = QwenProjector(race)
        self.k = cutoff(46,alpha)
        self.heads_only = heads_only
        self.used = set()
        self.rng = np.random.default_rng(seed)
        self.private = Random((int(seed)<<16)+4607)
        self.attempts = self.active = 0

    def choose(self,prefix,ids,prob):
        """Return the chosen raw token ID. Prefix excludes the prompt and can include masks."""
        if any(v>=PAD for v in prefix):
            return int(ids[weighted_choice(prob,self.rng)])
        address,codes = self.project(prefix,ids)
        raw = self.race.tok.decode(prefix,skip_special_tokens=False)
        if address not in self.used and "\ufffd" not in raw and len(words(raw))==47:
            _,rows = self.reader.rows(raw)
            scores = list(map(self.reader.score,rows))
            d = max(required(sum(scores),max(scores),self.k))
            if 0<beta(d)<1:
                self.attempts += 1
                j = controlled(prob,codes,address,self.race,self.used,d,self.private,
                               heads_only=self.heads_only)
                self.active += int(address in self.used)
                return int(ids[j])
        j,_ = compete(prob,codes,address,None,self.race,self.used,self.rng)
        return int(ids[j])
