"""S46-F. One lexical edge field for left, right and joint word-head completion."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
import hashlib
import math
import struct

import numpy as np
from scipy.special import gammainc, gammaincc, gammaincinv, gammainccinv

from wassermark.wordcode import MIN_WORDS, _PATTERN, words
from .trace import PAD, groups

MODES = ("F0","F1","F2","F3","F4")
Edge = tuple[int, int]


def transform(e):
    """Involution between clock time and the positive Fisher score."""
    times = np.asarray(e,dtype=float)
    with np.errstate(divide="ignore"):
        return np.where(times<math.log(2.),-np.log(-np.expm1(-times)),-np.log1p(-np.exp(-times)))


def clock(times):
    """Exponential clock from either one or two independent edge times."""
    if len(times) == 1:
        return float(times[0])
    if len(times) != 2:
        raise ValueError("one or two edges required")
    s = float(np.sum(transform(times)))
    return -math.log(gammainc(2,s)) if s < 1. else -math.log1p(-gammaincc(2,s))


def split(t,u):
    """Conditional inverse for two F scores: total and a uniform proportion."""
    t = np.asarray(t,dtype=float)
    u = np.asarray(u,dtype=float)
    if np.any((u<=0)|(u>=1)):
        raise ValueError("uniform must be interior")
    s = np.where(t<math.log(2.),gammainccinv(2,-np.expm1(-t)),gammaincinv(2,np.exp(-t)))
    return transform(s*u),transform(s*(1.-u))


def canonical(raw):
    return raw.lower().replace("ё","е")


@dataclass(frozen=True)
class Window:
    labels: list
    left: int | None
    right: int | None
    prefix: bool
    right_ok: set


class Lexicon:
    """Only contiguous revealed fragments. Actual unseen tokens are never used."""
    def __init__(self,tok):
        self.tok = tok

        @lru_cache(maxsize=16384)
        def head(term):
            return tok.encode(" "+term,add_special_tokens=False).ids[0]
        self.head = head

        @lru_cache(maxsize=16384)
        def token(v):
            if v>=PAD:
                return None
            raw = canonical(tok.decode([int(v)],skip_special_tokens=False))
            groups = list(_PATTERN.finditer(raw))
            if len(groups) != 1 or "\ufffd" in raw:
                return None
            m = groups[0]
            return head(m[0]),m.start()>0,m.end()<len(raw)
        self.token = token

    def edges(self,text,limit=None):
        sequence = [self.head(t) for t in words(text)[:limit]]
        return len(sequence),list(dict.fromkeys(zip(sequence,sequence[1:])))

    def view(self,seen,slot,ids):
        if slot in seen:
            raise ValueError("slot already filled")
        start = end = slot
        while seen.get(start-1,PAD)<PAD:
            start -= 1
        while seen.get(end+1,PAD)<PAD:
            end += 1
        left = canonical(self.tok.decode([seen[j] for j in range(start,slot)],skip_special_tokens=False))
        right = canonical(self.tok.decode([seen[j] for j in range(slot+1,end+1)],skip_special_tokens=False))
        lforms = list(_PATTERN.finditer(left))
        r = _PATTERN.search(right)
        last = lforms[-1] if lforms else None
        a = b = None
        if last and (start==0 or last.start()>0) and "\ufffd" not in left[max(0,last.start()-1):]:
            a = self.head(last[0])
        if r and "\ufffd" not in right[:r.end()+1]:
            b = self.head(r[0])
        # Without a leading separator in the new token, its head must start
        # at the document beginning or immediately after a visible separator.
        begins = slot == 0 or bool(left) and left[-1] != "\ufffd" and (not last or last.end()<len(left))
        labels, right_ok = [], set()
        for i,v in enumerate(ids):
            data = self.token(v)
            if data is None or not (begins or data[1]):
                labels.append(None)
            else:
                labels.append(data[0])
                if b is not None and (data[2] or r.start()>0):
                    right_ok.add(i)
        return Window(labels,a,b,start==0,right_ok)


@dataclass
class Round:
    codes: list
    q: dict
    pairs: dict
    live: float
    backward: set

    def retire(self, winner, mode):
        """For F4 only, unspent residuals of single losing clocks may be reused."""
        return {e for x,keys in self.pairs.items() if mode!="F4" or x==winner or len(keys)>1
                for e in keys}


def plan(v,p,spent,mode):
    if mode not in MODES:
        raise ValueError("unknown insertion rule")
    possible = {}
    for i,x in enumerate(v.labels):
        if x is None or p[i]<=0 or (mode=="F0" and not v.prefix):
            continue
        options = set()
        if v.left is not None:
            options.add((v.left,x))
        if mode not in ("F0","F1") and i in v.right_ok:
            options.add((x,v.right))
        if x not in possible:
            possible[x] = options
        else:
            possible[x].intersection_update(options)
    for x,edges in possible.items():
        edges.difference_update(spent)
        if mode=="F2" and (v.left,x) in edges:
            edges.intersection_update([(v.left,x)])
    use = Counter(e for edges in possible.values() for e in edges)
    safe = {x:tuple(sorted(e for e in edges if use[e]==1)) for x,edges in possible.items()}
    active = {x:edges for x,edges in safe.items() if edges}
    codes = [x if x in active else None for x in v.labels]
    q,live = groups(codes,p)
    backward = {x for x,edges in active.items() if (x,v.right) in edges and (x,v.right)!=(v.left,x)}
    return Round(codes,q,active,live,backward)


class Field:
    """One random table per response in the model. The detector never sees the schedule."""
    def __init__(self,tok,key):
        if not isinstance(key,bytes) or len(key)!=32:
            raise ValueError("expected a 32-byte experimental key")
        self.lex = Lexicon(tok)
        self.key = key

    def time(self,pair):
        h = hashlib.blake2b(struct.pack("<II",*pair),key=self.key,person=b"S46-edge",digest_size=8).digest()
        u = ((int.from_bytes(h,"little")>>12)+.5)*2.**-52
        return -math.log(u)

    def detect(self,text):
        wc,keys = self.lex.edges(text)
        if wc<MIN_WORDS or not keys:
            return dict(words=wc,edges=len(keys),p=1.)
        total = float(np.sum(transform([self.time(e) for e in keys])))
        p = min(1.,float(gammaincc(len(keys),total))+len(keys)*2.**-53)
        return dict(words=wc,edges=len(keys),p=p)


class Writer:
    """One trajectory. Feed final selected slots, never an intermediate mask sample."""
    def __init__(self,field,seed,mode="F4"):
        if mode not in MODES:
            raise ValueError("unknown insertion rule")
        self.field,self.mode = field,mode
        self.rng = np.random.default_rng(seed)
        self.seen,self.debt,self.spent = {},{},set()

    def choose(self,slot,ids,p):
        p = np.asarray(p,dtype=float)
        if p.shape!=(len(ids),) or not np.isfinite(p).all() or p.min()<0 or abs(p.sum()-1.)>1e-8:
            raise ValueError("invalid input distribution")
        v = self.field.lex.view(self.seen,slot,ids)
        trial = plan(v,p,self.spent,self.mode)
        j = int(self.rng.choice(len(ids),p=p))
        if trial.codes[j] is not None and len(trial.q)>1:
            durations = {}
            for x,keys in trial.pairs.items():
                residuals = [self.field.time(e)-self.debt.get(e,0.) for e in keys]
                if min(residuals)<=0:
                    raise ArithmeticError("invalid remaining time")
                durations[x] = clock(residuals)/trial.q[x]
            winner = min(durations,key=durations.get)
            self.spent.update(trial.retire(winner,self.mode))
            for x,keys in trial.pairs.items():
                if self.mode=="F4" and x!=winner and len(keys)==1:
                    e = keys[0]
                    self.debt[e] = self.debt.get(e,0.)+trial.q[x]*durations[winner]
            support = [i for i,x in enumerate(trial.codes) if x==winner]
            j = int(self.rng.choice(support,p=p[support]/sum(p[support])))
        self.seen[slot] = int(ids[j])
        return int(ids[j])
