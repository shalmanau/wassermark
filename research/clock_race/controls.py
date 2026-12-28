"""One-bit ClockMark and MarkLLM KGW controls used in the T1-F comparison.

ClockMark is implemented from arXiv:2610.27079 sections 3.1-3.4. The MarkLLM
KGW CPU permutation protocol is the left/time configuration, width one, from
THU-BPM/MarkLLM 55218a9f97 (Apache 2.0). Both readers have native and
canonical views; neither receives prompts, lengths or generator state.
"""
from __future__ import annotations

from collections import defaultdict
from functools import lru_cache
import math
import struct
import numpy as np
from scipy.special import gammaincc, ndtr, ndtri
from scipy.stats import hypergeom
import torch

from wassermark.clock_race import ClockRace, ClockSampler
from wassermark.projected_race import weighted_choice
from wassermark.prose_token import VOCAB


class RawPair:
    def __init__(self):
        self.previous = None

    def code(self, t):
        return struct.pack('<II', self.previous, int(t))


class AdjacentRace:
    """Races attached to the preceding raw output token, +1 fixed direction."""
    def __init__(self, key, rng):
        self.classes = RawPair()
        self.race = ClockRace(self.classes, key)
        self.sampler = ClockSampler(self.race,rng)

    def draw(self, probability, ids, previous):
        if previous is None:
            return int(ids[weighted_choice(probability,self.sampler.rng)])
        self.classes.previous = int(previous)
        return self.sampler.draw(probability,ids)

    def detect(self, ids):
        pairs = sorted(set(zip(ids,ids[1:])))
        if not pairs:
            return dict(direction=1.,energy=1.,n=0)
        e = np.array([self.race.event(struct.pack('<II',int(a),int(b)),0) for a,b in pairs])
        z = ndtri(np.clip(np.exp(-e),1.e-300,np.nextafter(1.,0.))).sum()/math.sqrt(len(pairs))
        return dict(direction=float(ndtr(-z)),energy=float(gammaincc(.5,.5*z*z)),n=len(pairs))


@lru_cache(maxsize=512)
def green(seed, vocabulary=VOCAB):
    generator = torch.Generator(device='cpu').manual_seed(int(seed))
    rank = torch.randperm(vocabulary, generator=generator, device='cpu')
    chosen = torch.zeros(vocabulary, dtype=torch.bool, device='cpu')
    chosen[rank[:vocabulary//2]] = True
    return chosen


@lru_cache(maxsize=500)
def null_mass(n, vocabulary=VOCAB):
    """Hits for a distinct context are hypergeometric given its number of types."""
    return hypergeom.pmf(np.arange(n+1),vocabulary,vocabulary//2,n)


class KGW:
    def __init__(self, key, vocabulary=VOCAB):
        if math.gcd(int(key),vocabulary)!=1:
            raise ValueError('distinct contexts can collide under this key')
        self.key = int(key)
        self.vocabulary = vocabulary
        rng = torch.Generator(device='cpu').manual_seed(self.key)
        perm = torch.randperm(vocabulary, generator=rng, device='cpu').numpy()
        self.seeds = self.key*perm%vocabulary

    def mask(self, prev):
        return green(int(self.seeds[prev]),self.vocabulary)

    def bias(self, values, prev):
        if prev is not None:
            values[:self.vocabulary].add_(self.mask(prev).to(values.device),alpha=2.)

    def detect(self, ids):
        blocks = defaultdict(list)
        for a,b in zip(ids,ids[1:]):
            if 0<=a<self.vocabulary and 0<=b<self.vocabulary:
                blocks[int(a)].append(int(b))
        mass = np.ones(1)
        hits = total = unique_hits = 0
        for a,items in blocks.items():
            mask = self.mask(a).numpy()
            unique = np.unique(items)
            hits += int(mask[items].sum())
            total += len(items)
            unique_hits += int(mask[unique].sum())
            mass = np.convolve(mass,null_mass(len(unique),self.vocabulary))
        z = (hits-.5*total)/math.sqrt(.25*total) if total else -math.inf
        return dict(z=float(ndtr(-z)),pairs=min(1.,float(mass[unique_hits:].sum())),
                    n=total,distinct=len(mass)-1)
