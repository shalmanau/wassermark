"""Public word prefix addresses. Choices use only the already revealed left context."""
from __future__ import annotations

from collections import Counter
from functools import lru_cache
import math

import numpy as np

from research.trace_s49.steps import PAD
from wassermark.wordcode import _PATTERN
from .code import Field, W, LAW, Read, all_scores, project, index, OFFSET, read
from .race import Sampler

ALPHABET = "abcdefghijklmnopqrstuvwxyz" + "".join(chr(i) for i in range(ord("а"), ord("я")+1))
DIGIT = {x:i+1 for i,x in enumerate(ALPHABET)}
PROFILES = ("P2", "P1", "P3", "P2-early")


def label(w, d):
    num = 0
    for ch in w[:d]:
        num = 59*num+DIGIT[ch]
    return num


def frontier(raw, rule, *, terminal=False):
    """Slow definition returning every value already irrevocably revealed."""
    d = int(rule[1])
    s = raw.lower().replace("ё","е").rstrip("\ufffd")
    spans = list(_PATTERN.finditer(s))
    if (not terminal and spans and spans[-1].end()==len(s)
            and not rule.endswith("early") and len(spans[-1].group()) < d):
        spans.pop()
    return [label(x.group(), d) for x in spans]


def select_position(rows, p, used=frozenset()):
    """Maximize active information before any random number on this step is exposed."""
    best = None
    peak = -math.inf
    for pos in sorted(rows):
        if pos in used:
            continue
        codes = rows[pos]
        probs = Counter()
        for x,mass in zip(codes, p, strict=True):
            if x is not None and mass>0:
                probs[x] += float(mass)
        if not probs:
            continue
        score = -math.fsum(t*math.log(t) for t in probs.values())
        if score > peak:
            best, peak = (pos, codes, None, None), score
    return best


class Reveal:
    """Return all potential first announcements, including a final short word at EOS."""

    def __init__(self, tok):
        self.tok = tok
        self.one = lru_cache(maxsize=16384)(lambda i: tok.decode([i],skip_special_tokens=False))

    def candidates(self, prefix, ids, profiles=PROFILES):
        raw = self.tok.decode(prefix,skip_special_tokens=False)
        partial = raw.endswith("\ufffd")
        stable = raw.rstrip("\ufffd")
        lowered = stable.lower().replace("ё","е")
        spans = list(_PATTERN.finditer(lowered))
        tail = spans[-1].group() if spans and spans[-1].end()==len(lowered) else ""
        base = len(spans)-int(bool(tail))
        specs = []
        out = {}
        for rule in profiles:
            d = int(rule[1])
            early = rule.endswith("early")
            count = int(len(tail) >= (1 if early else d))
            out[rule] = {}
            specs.append((d, early, count, out[rule]))

        for col, v in enumerate(ids):
            terminal = v >= PAD
            if terminal:
                frag = ""
            elif partial:
                joined = self.tok.decode(prefix+[int(v)],skip_special_tokens=False)
                if not joined.startswith(stable):
                    raise ValueError("non-local byte decoder")
                frag = joined[len(stable):]
            else:
                frag = self.one(int(v))
            suffix = tail+frag.lower().replace("ё","е").rstrip("\ufffd")
            for j, hit in enumerate(_PATTERN.finditer(suffix)):
                w = hit.group()
                closed = terminal or hit.end() < len(suffix)
                for d, early, count, by_pos in specs:
                    if j < count or not (closed or early or len(w) >= d):
                        continue
                    if base+j not in by_pos:
                        by_pos[base+j] = [None]*len(ids)
                    by_pos[base+j][col] = label(w, d)
        return out


class PrefixField(Field):
    def __init__(self, seed, rule):
        if rule not in PROFILES:
            raise ValueError("invalid prefix rule")
        super().__init__(seed)
        self.rule = rule

    def layout(self, tok, text):
        ids = frontier(text, self.rule, terminal=True)
        return (np.array([self.base(i,t) for i,t in enumerate(ids)], np.uint8),
                np.array([self.row(i) for i in range(len(ids))], np.int64).reshape(-1,5))


class PrefixSampler(Sampler):
    def __init__(self, tok, seed, bits, value, rng, mode="C", rule="P2"):
        super().__init__(tok, seed, bits, value, rng, mode)
        self.field = PrefixField(seed, rule)
        self.reveal = Reveal(tok)

    def draw(self, probability, ids, prefix):
        views = None
        if all(t < PAD for t in prefix):
            rule = self.field.rule
            rows = self.reveal.candidates(prefix, ids, (rule,))[rule]
            views = select_position(rows, probability, self.finished)
        return self.compete(probability, ids, views)


def exact_letter(field, text, alpha=.01):
    """An exact P1 certificate. A counterexample includes a replacement one-letter word."""
    if field.rule != "P1":
        raise ValueError("P1 only")
    base, rows = field.layout(None, text)
    hit = read(base, rows, alpha)
    if not hit.detected or hit.certified:
        return hit, None
    m = index(hit.bits, hit.value)
    n = len(base)
    totals = all_scores(base, rows)
    margins = {b: a-LAW.cutoff(n,b,alpha) for b,a in totals.items()}
    gap = int(margins[hit.bits][hit.value or 0])
    shift = project(rows, m)
    truth = base ^ shift
    w = W[truth]
    letters = np.array([[field.base(i, j) for j in range(1,59)] for i in range(n)],np.uint8)
    y = letters ^ shift[:,None]

    def broken(i,j):
        return Read(hit.bits, hit.value, True, hit.p, hit.reason, False,
                    (int(i),int(letters[i,j]))), ALPHABET[j]

    fail = gap+W[y]-w[:,None] < 0
    if fail.any():
        return broken(*np.unravel_index(int(fail.argmax()), fail.shape))
    gains = W[y[:,:,None] ^ np.arange(32)]-W[y][:,:,None]
    damage, best = gains.max(axis=1), gains.argmax(axis=1)
    for b,a in margins.items():
        feasible = np.flatnonzero(a>=gap-132)
        feasible = feasible[feasible+OFFSET[b] != m]
        for j in range(0,len(feasible),256):
            choices = feasible[j:j+256]
            delta = project(rows,m^(OFFSET[b]+choices))
            gain = damage[np.arange(n)[:,None],delta]+w[:,None]-W[truth[:,None]^delta]
            ties = gain >= (gap-a[choices])[None,:]
            if ties.any():
                i,c = np.unravel_index(int(ties.argmax()), ties.shape)
                return broken(i, best[i,delta[i,c]])
    return Read(hit.bits, hit.value, True, hit.p, hit.reason, True), None
