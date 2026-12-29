"""S22. Couple private mass and fresh visible lexical events in one categorical draw.

The public reader is unchanged ProsePayload. A sampler lives for one answer.
"""
from __future__ import annotations

from collections import Counter
from functools import lru_cache
import math

import numpy as np
from scipy.special import gammainc, gammaincc

from .local_race import LocalRace, VOCAB
from .projector import QwenProjector
from .projected_race import compete, weighted_choice
from .wordcode import _PATTERN, lexical_text

MODES = ("s5", "aux", "group", "gap")
MASK = 151665


def events(ids):
    return tuple(zip(LocalRace.addresses(ids),ids,strict=True))


class EventProjector:
    """Candidate additions include re-tokenization of an unfinished word."""
    def __init__(self,writer):
        self.writer,self.tok = writer,writer.tok
        tok = self.tok

        @lru_cache(maxsize=16384)
        def decoded(token):
            return tok.decode([token],skip_special_tokens=False)

        @lru_cache(maxsize=32768)
        def piece(fragment):
            return tuple(tok.encode(fragment,add_special_tokens=False).ids)

        @lru_cache(maxsize=32768)
        def suffix(tail, after_first, token):
            raw = decoded(token)
            if raw.endswith("\ufffd"):
                return ()
            changed = lexical_text(tail+raw)
            return piece((" " if after_first else "")+changed) if changed else ()

        self.piece,self.suffix = piece,suffix

    def slow(self, prefix, ids):
        raw = self.tok.decode(prefix,skip_special_tokens=False)
        old = set(events(self.writer.ids(raw)))
        result = []
        for t in ids:
            if t>=VOCAB:
                result.append(())
                continue
            changed = self.tok.decode(prefix+[int(t)],skip_special_tokens=False)
            result.append(() if changed.endswith("\ufffd") else
                          tuple(e for e in events(self.writer.ids(changed)) if e not in old))
        return result

    def __call__(self,prefix,ids):
        raw = self.tok.decode(prefix,skip_special_tokens=False)
        if raw.endswith("\ufffd"):
            return self.slow(prefix,ids)
        raw = raw.lower().replace("ё","е")
        terms = list(_PATTERN.finditer(raw))
        tail = terms[-1].group() if terms and terms[-1].end()==len(raw) else ""
        first = len(terms)>int(bool(tail))
        stable = terms[:-1] if tail else terms
        fixed = self.tok.encode(" ".join(t.group() for t in stable),add_special_tokens=False).ids
        tally = Counter(fixed)
        start = (fixed[-1],tally[fixed[-1]]-1) if fixed else (-1,0)

        def extend(suffix):
            prev = start
            extra = {}
            for token in suffix:
                yield prev,token
                h = extra.get(token,0)
                prev = token,tally[token]+h
                extra[token] = h+1

        old = set(extend(self.piece((" " if first else "")+tail))) if tail else set()
        return [tuple(e for e in extend(self.suffix(tail,first,int(t))) if e not in old)
                if t<VOCAB else () for t in ids]


def organize(prob, choices, used):
    """Group by first fresh event. Reserve extra events only for one group."""
    groups,shared,owner = {},{},{}
    for j,(p,items) in enumerate(zip(prob,choices,strict=True)):
        if not p>0:
            continue
        fresh = tuple(e for e in items if e not in used)
        k = fresh[0] if fresh else None
        groups.setdefault(k,[]).append(j)
        if k is None:
            continue
        if k not in shared:
            shared[k] = list(fresh[1:])
        elif shared[k]:
            shared[k] = [e for e in shared[k] if e in fresh]
        for e in fresh:
            if owner.setdefault(e,k)!=k:
                owner[e] = None
    if not groups:
        raise ValueError("no selectable tokens")
    eligible = {}
    for key in groups:
        eligible[key] = () if key is None else (key,*(e for e in shared[key] if owner[e]==key))
    return groups,eligible


def _clock(values):
    """Negative log of a uniform rank, using the stable side of a gamma CDF."""
    d = len(values)
    if d==1:
        return -math.log(values[0])
    x = -math.fsum(math.log1p(-u) for u in values)
    if x>=d:
        return -math.log1p(-float(gammaincc(d,x)))
    f = float(gammainc(d,x))
    return -math.log(f) if f>0 else math.inf


def compete_visible(prob,choices,uniform,used,rng):
    """The private competitor participates even when a single visible class exists."""
    groups,eligible = organize(prob,choices,used)
    if len(groups)==1:
        return weighted_choice(prob,rng),()
    winner, best = None,math.inf
    for key,indices in groups.items():
        mass = math.fsum(float(prob[j]) for j in indices)
        if key is None:
            time = float(rng.exponential())
        else:
            values = []
            for e in eligible[key]:
                if e in used:
                    raise RuntimeError("an event was queried twice")
                used.add(e)
                values.append(uniform(*e))
            time = _clock(values)
        score = time/mass
        if score<best:
            winner,best = key,score
    if not math.isfinite(best):
        raise ArithmeticError("no finite race clock")
    options = groups[winner]
    j = options[0] if len(options)==1 else options[weighted_choice(np.asarray(prob)[options],rng)]
    return j,eligible[winner]


class VisibleSampler:
    """Draw after positions have been selected independently of the fresh marks."""
    def __init__(self,writer,rng,*,mode):
        if mode not in MODES or writer.plain:
            raise ValueError("unknown or unmarked profile")
        self.writer,self.rng,self.mode = writer,rng,mode
        self.simple = QwenProjector(writer)
        self.multi = EventProjector(writer)
        self.blank, = writer.tok.encode(" ",add_special_tokens=False).ids
        self.used = set()
        self.last = ()

    def draw(self, probability, ids, prefix):
        self.last = ()
        if any(t>=VOCAB for t in prefix):
            if (self.mode!="gap" or prefix[-1]>=VOCAB or
                    any(t>=VOCAB and t!=MASK for t in prefix)):
                return int(ids[weighted_choice(probability,self.rng)])
            prefix = [self.blank if t==MASK else t for t in prefix]
        if self.mode in ("s5","aux"):
            address,codes = self.simple(prefix,ids)
            if self.mode=="s5":
                j,win = compete(probability,codes,address,None,self.writer,self.used,self.rng)
                if win is not None:
                    self.last = ((address,win),)
                return int(ids[j])
            choices = [() if c is None else ((address,c),) for c in codes]
        else:
            choices = self.multi(prefix,ids)
        j,self.last = compete_visible(probability,choices,self.writer.uniform,self.used,self.rng)
        return int(ids[j])
