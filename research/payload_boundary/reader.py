"""S38. Read the original Qwen event addresses. No change to writers or CLI."""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
from scipy.special import gammaincc

from wassermark.local_race import LocalRace
from wassermark.score_powers import PowerLaw, _EPS, _MAX_WORK, _TRIM, _joint_sf
from wassermark.walsh_clock import Decoding, WEIGHTS, decide, scores
from wassermark.walsh_local import cell
from wassermark.wordcode import MIN_WORDS, words

MODES = ("A", "H", "D")
KEYS = (3643, 3671, 3691)
ALPHAS = (.01, .001)


def secret(key):
    return np.random.default_rng([8, key]).bytes(32)


class Double:
    """Upper bound on the tail of 2 X_h + X_r, the two sums independent."""
    def __init__(self):
        self.one = PowerLaw(WEIGHTS, max_cache_bytes=64*1024*1024)
        self.two = PowerLaw(2*WEIGHTS, max_cache_bytes=64*1024*1024)

    def sf(self, h: int, r: int, s: int):
        if h < 0 or r < 0:
            raise ValueError("negative count")
        if not h:
            return self.one.sf(r, s)
        if not r:
            return self.two.sf(h, s)
        if s <= 0:
            return 1.
        if s > (2*h+r)*int(WEIGHTS[-1]):
            return 0.
        # Same error bound as PowerLaw.bounds. Only the two inputs to the
        # final convolution differ. Use this cache from a single worker.
        with self.two._lock:
            a = self.two._row(h)
        with self.one._lock:
            b = self.one._row(r)
        k = s-a.start-b.start
        if k <= 0:
            return 1.
        discarded = 5*(h+r-1)*_TRIM
        if k >= len(a.mass)+len(b.mass)-1:
            return min(discarded, 1.)
        p = _joint_sf(a, b, k)
        if h+r <= 10:
            return p
        depth = a.depth+b.depth+len(a.mass)+len(b.mass)+2*min(len(a.mass), len(b.mass))+4
        if depth > _MAX_WORK:
            raise OverflowError("tail outside certified arithmetic range")
        q = math.nextafter(p/(1.-depth*_EPS), math.inf)
        return min(1., math.nextafter(q+discarded, math.inf))


@dataclass(frozen=True)
class Layout:
    wc: int
    events: list
    counts: dict
    head: np.ndarray

    @property
    def n(self):
        return len(self.events)


def layout(tok, text: str, *, limit=None):
    """Use the first ID of each non-initial word, not the next ID after it."""
    terms = words(text)[:limit]
    enc = tok.encode(" ".join(terms), add_special_tokens=False)
    ids = enc.ids
    events = list(zip(LocalRace.addresses(ids), ids, strict=True))
    counts = {cell(a, i): 1 for a, i in events}
    # In the pinned Qwen byte alphabet U+0120 denotes an ordinary ASCII space.
    head = np.fromiter((t.startswith("\u0120") for t in enc.tokens), bool, len(ids))
    if (len(counts) != len(events) or head.sum() != max(len(terms)-1, 0)
            or len(ids) and head[0]):
        raise ValueError("layout requires canonical Qwen words and unique addresses")
    return Layout(len(terms), events, counts, head)


def vectors(profile, layout, bits):
    symbols, rows = profile.encoders[bits].tables(layout.counts)
    all_scores = scores(symbols, rows, bits)
    head = layout.head
    h_scores = scores(symbols[head], rows[head], bits)
    return dict(A=all_scores, H=h_scores, D=all_scores+h_scores)


def widths(profile, layout, bits, law):
    """Read one known width, retaining raw maxima for measurement."""
    h, n, wc = int(layout.head.sum()), layout.n, layout.wc
    vs = vectors(profile, layout, bits)
    choices = {}
    for mode, v in vs.items():
        units = h if mode=="H" else n
        if mode!="D":
            choice = decide(v, units=units, types=units, count_words=wc,
                            score_law=profile.score_law)
        else:
            best = int(v.argmax())
            s = int(v[best])
            p = min(1., len(v)*law.sf(h, n-h, s)) if wc >= MIN_WORDS and n else 1.
            choice = Decoding(best, p, int(np.count_nonzero(v==s)), units, units)
        choices[mode] = choice
    return choices, vs


def read(profile, layout, law, *, truth=None):
    """Read all widths blindly. truth is used only to describe score allocation."""
    n = layout.n
    if layout.wc < MIN_WORDS:
        return {m:{b:Decoding(0,1.,1,0,0) for b in (0,8,16)} for m in MODES}, None
    total = -math.fsum(math.log1p(-profile.local.uniform(a, i)) for a,i in layout.events)
    marker = Decoding(0,float(gammaincc(n,total)),1,n,n)
    out = {m: {0: marker} for m in MODES}
    diagnostic = None
    for b in (8,16):
        choices, vs = widths(profile, layout, b, law)
        for m, z in choices.items():
            out[m][b] = z
        if truth and truth[0]==b:
            i = truth[1]
            diagnostic = dict(heads=int(layout.head.sum()), total=n,
                              sum_head=int(vs["H"][i]), sum_all=int(vs["A"][i]))
    return out, diagnostic


def known(choice):
    """Set p to one at a tie. Never break ties by an ordering of messages."""
    return choice.p if choice.units and choice.tied==1 else 1.
