"""S9c: simultaneous collision certificates for every S9b payload.

All calculations concern the finite error-correcting code on a *given*
editorial lattice. The map and offset are supplied to this verifier.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import reduce
from itertools import chain
from operator import xor

import numpy as np

from wassermark.word_payload import _indices
from wassermark.wordcode import MIN_WORDS, words
from .reader import mixtures


def _span(start, cols):
    values = [start]
    for v in cols:
        values += [x ^ v for x in values]
    return values


def _reduce(pivots, x, y):
    """Eliminate input constraints, taking along the indicated output."""
    while x:
        k = x.bit_length()-1
        if k not in pivots:
            break
        a, b = pivots[k]
        x ^= a
        y ^= b
    return x, y


class Projection:
    """Project A u = r onto the message and a label difference.

    Each output column stores the message in the low q bits and the
    difference of decoded and requested labels in the high bits.
    """

    def __init__(self, equations, outputs, q):
        self.pivots = {}
        self.q = q
        self.mask = qm = (1 << q)-1
        projected = {}
        self.free_disagreement = False
        for a, b in zip(equations,outputs,strict=True):
            x, y = _reduce(self.pivots, a, b)
            if x:
                self.pivots[x.bit_length()-1] = x, y
                continue
            # This generator is in the kernel of the center constraints.
            # Eliminate its low q output bits without touching the inputs.
            u, v = _reduce(projected, y & qm, y >> q)
            if u:
                projected[u.bit_length()-1] = u, v
            elif v:
                self.free_disagreement = True
        self.directions = [u | (v << q) for u, v in projected.values()]
        self.possible = self.free_disagreement or any(x >> q for x in self.directions)
        self.span = None

    def mark(self, rhs, intercept, bad):
        """Set every b for which at least one differently labelled alignment exists."""
        rest, value = _reduce(self.pivots, rhs, intercept)
        if rest:
            return
        if not self.possible and not value >> self.q:
            return  # the only admitted label is the requested label
        if self.span is None:
            self.span = _span(0,self.directions)
            if len(self.span) >= 64:
                self.span = np.asarray(self.span,dtype=np.uint64)
        if isinstance(self.span, list):
            for d in self.span:
                y = value ^ d
                if self.free_disagreement or y >> self.q:
                    bad[y & self.mask] = True
        else:
            y = self.span ^ value
            if not self.free_disagreement:
                y = y[y >> self.q != 0]
            bad[y & self.mask] = True


def _linear_inverse(basis, x):
    """Linear extension of the sender's elimination to unreachable targets."""
    selected = 0
    for bit, (v, mask) in sorted(basis.pivots.items(),reverse=True):
        if (x >> bit) & 1:
            x ^= v
            selected ^= mask
    return x, selected


def _masks(r, p, q):
    """Return reachable flags, a particular affine solution, and single kernel moves."""
    width = r.base.long if q == 16 else r.base.short
    low = (1 << width)-1
    f = r.base.header
    desired = (int(q == 16) << f) ^ r.base._offset ^ p.start
    basis = p.bases[width]
    a, mask = _linear_inverse(basis, desired & low)
    directions = [_linear_inverse(basis, 1 << (f+1+i)) for i in range(q)]
    feasible = np.equal(_span(a,(t[0] for t in directions)),0)
    flips = [0]
    for i, x in enumerate(p.columns):
        rest, used = basis.reduce(x & low)
        assert not rest
        kernel = used ^ (1 << i)
        if kernel:
            flips.append(kernel)
    # Every added relation contains its own distinct nonbasis coordinate.
    assert len(flips) == 1 + len(p.columns) - basis.rank
    return feasible, mask, [t[1] for t in directions], flips


def _events(r, n):
    """All pairs of edited position maps and receiver alignments.

    An arbitrary received symbol and a free repair in the same class may
    merge. An arbitrary class absorbs all other contributions to it.
    """
    cap = r.cap
    original = tuple(range(n))
    events = set()

    def add(seq, repair=None):
        uncertain = {min(i,cap-1) for i,x in enumerate(seq) if x < 0}
        if repair is not None:
            uncertain.add(repair)
        known = tuple((x,min(i,cap-1)) for i,x in enumerate(seq)
                      if x >= 0 and min(i,cap-1) not in uncertain)
        assert len(uncertain) <= 2
        events.add((known,tuple(sorted(uncertain))))

    def align(seq):
        m = len(seq)
        same, lost, added = r.hypotheses(m)
        if same:
            for j in range(min(m,cap)):
                add(seq,j)
        if lost:
            for j in range(min(m+1,cap)):
                add(seq[:j] + (-1,) + seq[j:])
        if added:
            for j in range(m):
                add(seq[:j] + seq[j+1:])

    for j in range(n):
        align(original[:j] + original[j+1:])
        align(original[:j] + (-1,) + original[j+1:])  # includes the unchanged string
    for j in range(n+1):
        align(original[:j] + (-1,) + original[j:])
    return sorted(events)


def _forms(r, src, fixed, directions, flips):
    """Linear representation of the symbols of every original sentence."""
    start, changes = [], []
    j = 0
    for i, row in enumerate(src):
        start.append(reduce(xor,(r.base.symbol(pair.first) for pair in row),0))
        for pair in row:
            changes.append((i,r.base.symbol(pair.first) ^ r.base.symbol(pair.other)))
            j += 1

    def values(mask, initial):
        x = initial.copy()
        for k in _indices(mask):
            i, delta = changes[k]
            x[i] ^= delta
        return x

    constants = [values(fixed ^ flip,start) for flip in flips]
    linear = [values(mask,[0]*len(src)) for mask in directions]
    # Lookup the contribution at each possible receiver group.
    result = {}
    for i in range(len(src)):
        for g in range(max(0,min(i-2,r.cap-1)),min(i+3,r.cap)):
            row = r.base._columns[g]
            result[i,g] = np.asarray(
                [row[x[i]] for x in chain(linear,constants)],dtype=np.uint64
            )
    return result


def _centers(r):
    """Constraint mask, required value, and decoded label bits."""
    f = r.base.header
    short, long = (1 << r.base.short)-1, (1 << r.base.long)-1
    return (
        (short ^ (255 << (f+1)), 0, 1023),
        (short, 1 << (f+9), 1023),
        (long ^ (65535 << (f+1)), 1 << f, 131071)
    )


def _bad(r, src, fixed, directions, flips):
    q, n = len(directions), len(src)
    bad = np.zeros((len(flips), 1 << q),dtype=np.bool_)
    maps = _forms(r,src,fixed,directions,flips)
    f = r.base.header
    events = _events(r,n)
    for known, uncertain in events:
        obs = np.zeros(q+len(flips),dtype=np.uint64)
        for address in known:
            obs ^= maps[address]
        raw = obs[:q].tolist()
        raw.extend(r.base.column(k,1 << j) for k in uncertain for j in range(5))
        constants = (obs[q:] ^ r.base._offset).tolist()
        for required, expected, label in _centers(r):
            equations = [v & required for v in raw]
            outputs = []
            for j,v in enumerate(raw):
                bit = 1 << j if j < q else 0
                difference = ((v >> f) & label) ^ (bit << 1)
                outputs.append((difference << q) | bit)
            relation = Projection(equations,outputs,q)
            for i,base in enumerate(constants):
                rhs = (base & required) ^ expected
                offset = (((base >> f) & label) ^ int(q == 16)) << q
                relation.mark(rhs,offset,bad[i])
    return bad, len(events)


def _costs(parts, active, flips):
    if all(p.cost == 1 for p in parts):
        return np.asarray([[(x ^ m).bit_count() for x in active] for m in flips],dtype=np.int32)
    return np.asarray([[sum(parts[j].cost for j in _indices(x ^ m)) for x in active]
                       for m in flips],dtype=np.float64)


def _lengths(src, active, flips):
    """Conservative common check with an exact fallback for short fragments."""
    lengths = [[(len(words(p.first)),len(words(p.other))) for p in row] for row in src]
    low = [sum(min(pair) for pair in row) for row in lengths]
    if min(low) < 1:
        raise ValueError("one sentence could vanish")
    if sum(low)-max(low) >= MIN_WORDS:
        return True

    def allowed(mask):
        j, total, largest = 0, 0, 0
        for row in lengths:
            size = 0
            for pair in row:
                size += pair[(mask >> j) & 1]
                j += 1
            total += size
            largest = max(largest,size)
        return total-largest >= MIN_WORDS

    return np.asarray([[allowed(x ^ m) for x in active] for m in flips])


@dataclass
class Catalog:
    rank: int
    width: int
    admissible: bool
    alignments: int
    reachable: np.ndarray
    particular: list[int]
    flips: list[int]
    ok: np.ndarray
    costs: np.ndarray

    def winners(self):
        """Index of the first good mask, its attempt number, and selected cost."""
        # S9b tests the original mask first, even if a different one is cheaper.
        best = np.full(len(self.reachable),-1,dtype=np.int32)
        chosen = np.full(len(self.reachable),np.inf)
        for j in range(len(self.flips)):
            use = self.ok[j] & (best != 0) & (self.costs[j] < chosen)
            chosen[use] = self.costs[j,use]
            best[use] = j
        before = np.zeros(len(self.reachable),dtype=np.int32)
        for j in range(1,len(self.flips)):
            x = self.costs[j]
            before += (x < chosen) | ((x == chosen) & (j < best))
        tries = np.where(best == -1,0,np.where(best == 0,1,2+before))
        return best, tries, chosen


def compute(r, src, bits, *, mixed=False):
    if r.t != 1 or bits not in (8,16):
        raise ValueError("S9c verifies one edit, specify 8 (including marker) or 16 bits")
    q = 16 if bits == 16 else 9
    size = 65536 if q == 16 else 257
    p = r.base.prepare(src)
    reach, mask, directions, flips = _masks(r,p,q)
    if mixed:
        flips = [0, *mixtures(flips[1:],q)]
    particular = _span(mask,directions)[:size]
    admissible = r.admissible(len(src))
    reach = reach[:size] & admissible
    width = r.base.long if q == 16 else r.base.short
    costs = _costs(p.parts,particular,flips)
    if not reach.any():
        return Catalog(p.rank(bits),width,admissible,0,reach,particular,flips,
                       np.zeros(costs.shape,dtype=np.bool_),costs)
    bad, events = _bad(r,src,mask,directions,flips)
    ok = ~bad[:,:size] & _lengths(src,particular,flips) & reach[None,:]
    return Catalog(p.rank(bits),width,admissible,events,reach,particular,flips,ok,costs)
