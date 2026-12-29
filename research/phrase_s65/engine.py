"""Finite text search and exact coverage of a fresh additive shift.

Public demonstration seeds. No assumptions on the distribution of rank()
are used in the shift calculation.
"""
from __future__ import annotations

from hashlib import blake2b
from itertools import islice
from random import Random

import numpy as np

from wassermark.wordcode import words
from research.prose_model.codec import SIZE as R, code
from research.prose_model.priced import OFFSET, wide_decode

M = 676
HU = 7*26+20
RAW = 0x6875
LIMIT = 250_000
SEEDS = (2027, 2039, 2053)
Q = {"one": R//(100*M), "tenth": R//(1000*M), "bytes": R//(100*65536)}
PROFILES = ("one", "tenth", "wide", "agreed", "bytes")


def rank(buf):
    return int.from_bytes(blake2b(buf, digest_size=8, person=b"S65.words.v1").digest(),
                          "little") % R


def shift(seed):
    return Random(seed).getrandbits(27)


def targets(profile):
    """Integer half-open ranges for the predeclared payload hu."""
    if profile == "agreed":
        return [((HU*R+M-1)//M, ((HU+1)*R+M-1)//M)]
    if profile == "wide":
        start = 8*code(16, RAW)
        extra = OFFSET+1024*HU
        return [(start,start+8), (extra,extra+1024)]
    index = RAW if profile == "bytes" else HU
    return [(index*Q[profile], (index+1)*Q[profile])]


def read(text, z, profile):
    """Decode only this normalized text. Return (width, int) or None."""
    seq = words(text)
    if not seq:
        return None
    h = (rank(" ".join(seq).encode())+z) % R
    if profile == "wide":
        return wide_decode(h)
    if profile == "bytes":
        number = h//Q[profile]
        return (16,number) if number < 65536 else None
    number = h*M//R if profile == "agreed" else h//Q[profile]
    if number >= M:
        return None
    a,b = divmod(number,26)
    return 16,(97+a)*256+97+b


def gaps(values, size=R):
    a = np.sort(np.asarray(values, dtype=np.int64))
    if not len(a):
        return a
    return np.diff(a, append=a[0]+size)


def mass(values, intervals, size=R, steps=None):
    """Count exactly how many integer shifts cover at least one target."""
    if not intervals or not len(values):
        return 0
    if len(intervals) == 1:
        a,b = intervals[0]
        if steps is None:
            steps = gaps(values,size)
        return int(np.minimum(steps,b-a).sum())
    # Nonuniform widths. Sweep all arcs in increasing order of their start.
    # The longest overhang at the origin is present before the first arc.
    v = np.asarray(values,dtype=np.int64)
    starts = np.concatenate([(a-v)%size for a,_ in intervals])
    ends = starts+np.repeat([b-a for a,b in intervals],len(v))
    order = np.argsort(starts)
    top = np.maximum.accumulate(ends[order])
    previous = np.maximum(np.roll(top,1),top[-1]-size)
    previous[0] = top[-1]-size
    return int(np.maximum(0,top-np.maximum(previous,starts[order])).sum())


def suffix(rows, budget):
    """Number of paths for each exact remaining distance."""
    ways = [[0]*(budget+1) for _ in range(len(rows)+1)]
    ways[-1][0] = 1
    for i in reversed(range(len(rows))):
        for v in rows[i]:
            for d in range(v.edits,budget+1):
                ways[i][d] += ways[i+1][d-v.edits]
    return ways


def unrank(rows, ways, ordinal):
    """Order by sum of costs, then lexicographic indexes in the sentence rows."""
    if ordinal < 0:
        raise IndexError(ordinal)
    for d,total in enumerate(ways[0]):
        if ordinal < total:
            break
        ordinal -= total
    else:
        raise IndexError(ordinal)
    path = []
    for i,row in enumerate(rows):
        for v in row:
            if v.edits > d:
                continue
            n = ways[i+1][d-v.edits]
            if ordinal < n:
                path.append(v)
                d -= v.edits
                break
            ordinal -= n
        else:
            raise AssertionError("incorrect suffix counts")
    return path


def ranks(rows, ways, limit=LIMIT):
    data = [[(b" ".join(s.encode() for s in v.seq),v.edits) for v in row]
            for row in rows]
    buf = [b""]*len(data)

    def visit(i,d):
        if i == len(data):
            yield rank(b" ".join(buf))
            return
        tail = ways[i+1]
        for s,cost in data[i]:
            if cost <= d and tail[d-cost]:
                buf[i] = s
                yield from visit(i+1,d-cost)

    all_ranks = (h for d,n in enumerate(ways[0]) if n for h in visit(0,d))
    n = min(limit,sum(ways[0]))
    return np.fromiter(islice(all_ranks,n),dtype=np.int64,count=n)


def trial(rows, ways, a, seed, profile, emit):
    z = shift(seed)
    h = (a+z)%R
    hit = np.zeros(len(a),dtype=bool)
    for low,high in targets(profile):
        hit |= (h >= low) & (h < high)
    out = {"seed":seed, "target":bool(hit.any())}
    if profile in ("one","tenth","agreed"):
        numbers = h*M//R if profile == "agreed" else h//Q[profile]
        out["letters"] = int(len(np.unique(numbers[numbers<M])))
    if out["target"]:
        j = int(hit.argmax())
        path = unrank(rows,ways,j)
        whole = "".join(v.text for v in path)
        assert read(whole,z,profile) == (16,RAW)
        out.update(steps=j+1, edits=sum(v.edits for v in path),
                   patches=sum(len(v.changes) for v in path),
                   sentences=sum(bool(v.changes) for v in path))
        if emit and profile in ("one","agreed"):
            out["text"] = whole
    return out


def evaluate(rows, budget, tight, full=True, limit=LIMIT):
    ways = suffix(rows,budget)
    a = ranks(rows,ways,limit)
    total = sum(ways[0])
    out = {"versions":[len(row) for row in rows], "counts":ways[0],
           "formal":total,"examined":len(a),"distinct_labels":int(len(np.unique(a)))}
    frontier = []
    end = 0
    for cost,n in enumerate(ways[0]):
        end += n
        if n and end-n < len(a):
            seen = a[:end]
            frontier.append([cost,len(seen),mass(seen,targets("one"))])
    out["frontier"] = frontier
    if full:
        out["tight_n"] = sum(ways[0][:tight+1])
        out["tight_successes"] = mass(a[:out["tight_n"]],targets("one"))
    profiles = PROFILES if full else ("one","agreed")
    steps = gaps(a)
    for profile in profiles:
        spans = targets(profile)
        exact = mass(a,spans,steps=steps)
        upper = min(R,exact+(total-len(a))*sum(b-a for a,b in spans))
        out[profile] = {
            "shifts":exact,"upper_no_limit":upper,
            "trials":[trial(rows,ways,a,seed,profile,emit=full) for seed in SEEDS],
        }
    return out
