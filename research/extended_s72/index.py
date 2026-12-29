"""Enumerative coding of fact sets by two checks over GF(41)."""

from functools import lru_cache
import math

import numpy as np


N = 40
M = 65_537                   # one marker plus all two-byte messages
P = 41
HALF = pow(2, -1, P)


def color(labels):
    return sum(labels) % P, sum(x*x for x in labels) % P


def shift(target, by):
    return (target[0]-by[0]) % P, (target[1]-by[1]) % P


def repair(top, target):
    """Return the sole set of the right color within one exchange, if any."""
    a,b = shift(target, color(top))
    if a == 0:
        return top if b == 0 else None
    x = HALF*(b*pow(a, -1, P)+a) % P
    y = (x-a) % P
    if not 1 <= x <= N or x in top or y not in top:
        return None
    return (top - {y}) | {x}


def fact_blocks(perm, forbidden):
    """An independent block is a singleton or one forbidden pair."""
    paired = {a for pair in forbidden for a in pair}
    groups = [tuple(sorted(perm[a] for a in pair)) for pair in forbidden]
    groups.extend((label,) for a,label in enumerate(perm) if a not in paired)
    return tuple(sorted(groups))


class Index:
    """One label or none per block. Labels 1..40, physical positions 0..39."""
    def __init__(self, k, blocks=None):
        blocks = tuple((i,) for i in range(1,N+1)) if blocks is None else blocks
        if not (1 <= k <= len(blocks) and all(blocks)
                and sorted(x for group in blocks for x in group) == list(range(1,N+1))):
            raise ValueError("invalid fact blocks")
        self.blocks = blocks
        self.k = k
        a = np.zeros((len(blocks)+1,k+1,P,P), dtype=np.int64)
        a[-1,0,0,0] = 1
        for i in range(len(blocks)-1,-1,-1):
            a[i] = a[i+1]
            for label in blocks[i]:
                a[i,1:] += np.roll(a[i+1,:-1], (label,label*label % P),(-2,-1))
        a.flags.writeable = False
        self.dp = a
        self.counts = a[0,k]
        self.total = int(self.counts.sum())
        if self.total > math.comb(N,k):
            raise AssertionError("an invalid count exceeded the entire layer")

    def rank(self, labels, target):
        """Return None outside the selected color or allowed content family."""
        if len(labels) != self.k or color(labels) != target:
            return None
        a,b = target
        rank,r = 0,self.k
        for i,group in enumerate(self.blocks):
            label = next((x for x in group if x in labels), None)
            if label is None:
                continue
            tail = self.dp[i+1]
            rank += int(tail[r,a,b])
            r -= 1
            for z in group:
                if z == label:
                    break
                rank += int(tail[r,(a-z)%P,(b-z*z)%P])
            a,b = (a-label)%P,(b-label*label)%P
        if r or a or b:
            return None
        return rank

    def unrank(self, rank, target):
        if not 0 <= rank < int(self.counts[target]):
            raise ValueError("unassigned rank")
        a,b = target
        r = self.k
        out = set()
        for i,group in enumerate(self.blocks):
            if r == 0:
                break
            tail = self.dp[i+1]
            passed = int(tail[r,a,b])
            if rank < passed:
                continue
            rank -= passed
            r -= 1
            for z in group:
                x,y = (a-z)%P,(b-z*z)%P
                passed = int(tail[r,x,y])
                if rank < passed:
                    out.add(z)
                    a,b = x,y
                    break
                rank -= passed
            else:
                raise AssertionError("no valid continuation")
        if rank or r or a or b:
            raise AssertionError("incomplete plan")
        return frozenset(out)


@lru_cache(maxsize=2)
def free_index(k):
    return Index(k)


def shell_counts(k):
    """All ordered distinct, same-color pairs vs. all disjoint ones."""
    rows = free_index(k).dp[0]
    totals,disjoint = [0],[0]
    for j in range(1,k+1):
        # The sum for k=15 is close to 10^18. Avoid overflow on larger k.
        total = sum(int(t)*(int(t)-1) for t in rows[j].flat)
        totals.append(total)
        disjoint.append(total-sum(
            math.comb(N-2*u,j-u)*disjoint[u] for u in range(1,j)))
    return totals,disjoint

