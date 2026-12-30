"""Find nonoverlapping changes with a prescribed binary sum.

Each half-open interval already includes every boundary transition affected
by the edit. The caller must compute these intervals before using the solver.
Small searches are exact. Large searches have a deterministic work budget
and may miss solutions. See research/meaning_select/.
"""
from __future__ import annotations

from bisect import bisect_left, bisect_right
from dataclasses import dataclass
from heapq import heappop, heappush
from itertools import combinations, groupby
import math
from random import Random
from typing import Sequence

from .word_payload import BinaryBasis, _indices

_HALF = 100_000
_CELLS = 240_000


@dataclass(frozen=True)
class Choice:
    start: int
    end: int
    delta: int
    cost: float

    def __post_init__(self):
        if type(self.start) is not int or type(self.end) is not int or self.start >= self.end:
            raise ValueError("expected a nonempty half-open integer interval")
        if type(self.delta) is not int or self.delta < 0:
            raise ValueError("expected a nonnegative binary contribution")
        if not math.isfinite(self.cost) or self.cost < 0:
            raise ValueError("cost must be finite and nonnegative")


@dataclass(frozen=True, slots=True)
class _Edge:
    start: int
    end: int
    delta: int
    price: int
    index: int
    flag: int


def _suffix(rows):
    """Count all compatible subsets of each suffix of a start-sorted list."""
    starts = [c.start for c in rows]
    counts = [1] * (len(rows) + 1)
    for i in range(len(rows) - 1, -1, -1):
        counts[i] = counts[i + 1] + counts[bisect_left(starts, rows[i].end)]
    return counts


def capacity(choices: Sequence[Choice]) -> float:
    """log2(number of paths, including empty), before any XOR projection."""
    return math.log2(_suffix(sorted(choices, key=lambda x: x.start))[0])


def _edges(choices, width):
    """Remove redundant alternatives, retaining original index masks."""
    projection = (1 << width) - 1
    best = {}
    for i, c in enumerate(choices):
        v = c.delta & projection
        if not v:
            continue
        key = c.start, c.end, v
        if key not in best or c.cost < choices[best[key]].cost:
            best[key] = i
    # Finite binary floats share a power-of-two denominator. This avoids
    # changing a comparison through rounding in a different summation order.
    costs = (choices[j].cost for j in best.values())
    ratios = [(n if type(n) is int else float(n)).as_integer_ratio() for n in costs]
    scale = max((den for _, den in ratios), default=1)
    edges = []
    for ((a, b, d), j), (num, den) in zip(best.items(), ratios, strict=True):
        # Break price ties by number of changes, then by original index mask.
        price = (num * (scale // den)) * (len(choices) + 1) + 1
        edges.append(_Edge(a, b, d, price, j, 1 << j))
    return sorted(edges, key=lambda c: (c.start, c.end, c.index))


def _split(rows):
    """Minimize the larger path count across all cuts in start order."""
    suffix = _suffix(rows)
    best = suffix[0], 0
    active = []
    prefix = ready = 1
    for i, c in enumerate(rows, 1):
        while active and active[0][0] <= c.start:
            ready += heappop(active)[1]
        heappush(active, (c.end, ready))
        prefix += ready
        best = min(best, (max(prefix, suffix[i]), i))
        if prefix >= suffix[i]:
            break
    return best


def _join(rows, cut, target):
    """Exact meet-in-the-middle, with a moving boundary across both halves."""
    left = sorted(rows[:cut], key=lambda c: c.end)
    right = rows[cut:]
    ends = [c.end for c in left]
    starts = [c.start for c in right]
    prev = [bisect_right(ends, c.start) for c in left]
    after = [bisect_left(starts, c.end) for c in right]
    table = {0: (0, 0)}
    best = None

    def add(stop, value, price, mask):
        node = price, mask
        if value not in table or node < table[value]:
            table[value] = node
        for j in range(stop):
            edge = left[j]
            add(prev[j], value ^ edge.delta, price + edge.price, mask | edge.flag)

    def visit(start, need, price, mask):
        nonlocal best
        if best is not None and price > best[0]:
            return
        found = table.get(need)
        if found is not None:
            node = price + found[0], mask | found[1]
            if best is None or node < best:
                best = node
        for j in range(start, len(right)):
            edge = right[j]
            visit(after[j], need ^ edge.delta, price + edge.price, mask | edge.flag)

    # Every nonempty right subset has a unique first interval. At this
    # point the table contains only left subsets ending no later than it.
    k = 0
    for i, c in enumerate(right):
        while k < len(left) and left[k].end <= c.start:
            e = left[k]
            add(prev[k], e.delta, e.price, e.flag)
            k += 1
        visit(after[i], target ^ c.delta, c.price, c.flag)
    for j in range(k, len(left)):
        e = left[j]
        add(prev[j], e.delta, e.price, e.flag)
    only = table.get(target)
    return only if only is not None and (best is None or only < best) else best


def _dynamic(rows, target):
    """Exact weighted interval scheduling indexed by reachable binary sums."""
    ordered = sorted(rows, key=lambda c: c.end)
    ends = [c.end for c in ordered]
    memory = [{0: (0, 0)}]
    for c in ordered:
        current = memory[-1].copy()
        earlier = memory[bisect_right(ends, c.start)]
        for old, (price, mask) in earlier.items():
            value = old ^ c.delta
            node = price + c.price, mask | c.flag
            if value not in current or node < current[value]:
                current[value] = node
        memory.append(current)
    return memory[-1].get(target)


def _small(rows, target):
    """Best solution with one or two intervals, using a single sweep."""
    table = {0: (0, 0)}
    ended = sorted(rows, key=lambda c: c.end)
    j = 0
    best = None
    for c in rows:
        while j < len(ended) and ended[j].end <= c.start:
            e = ended[j]
            node = e.price, e.flag
            if e.delta not in table or node < table[e.delta]:
                table[e.delta] = node
            j += 1
        prev = table.get(target ^ c.delta)
        if prev is not None:
            node = prev[0] + c.price, prev[1] | c.flag
            if best is None or node < best:
                best = node
    return best


def _conflicts(rows):
    """Bit mask of overlapping intervals for each edge, excluding itself."""
    starts = [c.start for c in rows]
    flags = [0]
    for c in rows:
        flags.append(flags[-1] | c.flag)
    ended = sorted(rows, key=lambda c: c.end)
    out = [0] * max(c.index + 1 for c in rows)
    closed = j = 0
    for c in rows:
        while j < len(ended) and ended[j].end <= c.start:
            closed |= ended[j].flag
            j += 1
        out[c.index] = flags[bisect_left(starts, c.end)] ^ closed ^ c.flag
    return out


def _coset(rows, basis, point):
    """Enumerate all linear solutions in Gray order when the nullity is small."""
    conflicts = _conflicts(rows)
    prices = [0] * len(conflicts)
    moves = []
    for c in rows:
        prices[c.index] = c.price
        _, mask = basis.reduce(c.delta)
        if mask != c.flag:
            moves.append(mask ^ c.flag)
    best = None
    for k in range(1 << len(moves)):
        if k:
            point ^= moves[(k & -k).bit_length() - 1]
        price = 0
        for i in _indices(point):
            if conflicts[i] & point:
                break
            price += prices[i]
        else:
            if best is None or (price, point) < best:
                best = price, point
    return best


def _cheap_paths(rows, limit):
    """Generate compatible subsets in price order, keeping a heap of siblings.

    The unused options at a node are stored in a bit mask in price order.
    Popping one option exposes its next sibling and its cheapest child.
    """
    yield 0, 0, 0
    if not rows:
        return
    order = sorted(rows, key=lambda e: (e.price, e.index))
    local = [_Edge(c.start, c.end, c.delta, c.price, j, 1 << j)
             for j, c in enumerate(order)]
    conflicts = _conflicts(sorted(local, key=lambda e: e.start))
    heap = []

    def push(price, value, mask, available):
        if available:
            j = (available & -available).bit_length() - 1
            heappush(heap, (price + order[j].price, j, value, mask, available & (available - 1)))

    push(0, 0, 0, (1 << len(rows)) - 1)
    for _ in range(limit - 1):
        if not heap:
            break
        price, j, value, mask, tail = heappop(heap)
        edge = order[j]
        push(price - edge.price, value, mask, tail)
        value ^= edge.delta
        mask |= edge.flag
        yield price, value, mask
        push(price, value, mask, tail & ~conflicts[j])


def _cheap_join(rows, target, rank):
    """Search low-price subsets of both halves, including expensive singletons."""
    _, cut = _split(rows)
    limit = min(16_384, 1 << ((rank + 1) // 2 + 1))
    edges = {c.index: c for c in rows}
    left = sorted((max((edges[j].end for j in _indices(mask)), default=-math.inf),
                   value, price, mask)
                  for price, value, mask in _cheap_paths(rows[:cut], limit))
    right = sorted((min((edges[j].start for j in _indices(mask)), default=math.inf),
                    value, price, mask)
                   for price, value, mask in _cheap_paths(rows[cut:], limit))
    table, k = {}, 0
    best = None
    for boundary, value, price, mask in right:
        while k < len(left) and left[k][0] <= boundary:
            _, x, cost, first = left[k]
            if x not in table or (cost, first) < table[x]:
                table[x] = cost, first
            k += 1
        match = table.get(target ^ value)
        if match is not None:
            node = price + match[0], mask | match[1]
            if best is None or node < best:
                best = node
    return best


def _box(alternatives):
    """A binary affine subspace of actual variants of one interval."""
    values = {0: None, **{c.delta: c for c in alternatives}}
    order = list(values)[:64]
    origin, directions = 0, [order[1]]
    # Equal XORs of two different pairs give an affine plane of four values.
    pairs = {}
    for u, v in combinations(order, 2):
        if u ^ v in pairs:
            origin, other = pairs[u ^ v]
            directions = [origin ^ other, origin ^ u]
            break
        pairs[u ^ v] = (u, v)
    span = {origin}
    for direction in directions:
        span.update([x ^ direction for x in span])
    for v in order:
        if v not in span:
            extra = {x ^ origin ^ v for x in span}
            if extra <= values.keys():
                directions.append(origin ^ v)
                span.update(extra)
    return origin, directions, values


def _grouped(rows, target, rank):
    """Use several dimensions per interval when its choices are structured."""
    groups = [sorted(group, key=lambda e: e.price)
              for _, group in groupby(rows, key=lambda e: (e.start, e.end))]
    if not any(len(group) >= 3 for group in groups):
        return None
    basis, count, end = BinaryBasis(), 0, None
    boxes, moves = [], []
    for group in sorted(groups, key=lambda g: (g[0].end, -g[0].start)):
        if end is not None and group[0].start < end:
            continue
        end = group[0].end
        origin, directions, values = _box(group)
        target ^= origin
        boxes.append((origin, directions, values))
        for v in directions:
            rest, mask = basis.reduce(v)
            if rest:
                basis.add(v, count)
            else:
                moves.append(mask ^ (1 << count))
            count += 1
        if basis.rank == rank:
            break
    rest, assignment = basis.reduce(target)
    if rest:
        return None

    def unpack(x):
        cost = mask = 0
        for v, directions, values in boxes:
            for d in directions:
                if x & 1:
                    v ^= d
                x >>= 1
            if v:
                choice = values[v]
                cost += choice.price
                mask |= choice.flag
        return cost, mask

    best = unpack(assignment)
    for move in moves[:64]:
        candidate = unpack(assignment ^ move)
        if candidate < best:
            best, assignment = candidate, assignment ^ move
    return best


def _residual(pivots, x):
    """Canonical coordinates modulo the basis, including missing pivot bits."""
    residual = mask = 0
    while x:
        i = x.bit_length() - 1
        pair = pivots.get(i)
        if pair is None:
            residual |= 1 << i
            x ^= 1 << i
        else:
            x ^= pair[0]
            mask ^= pair[1]
    return residual, mask


def _basis(order, conflicts, rank):
    """Build an independent basis of mutually compatible columns."""
    basis = BinaryBasis()
    blocked = selected = 0
    for c in order:
        if c.flag & blocked:
            continue
        if basis.add(c.delta, c.index):
            selected |= c.flag
            blocked |= conflicts[c.index]
            if basis.rank == rank:
                break
    return basis, selected


def _fill(rows, basis, selected, target, deficit, consider):
    """Join small sets in the quotient by the compatible basis."""
    need, point = _residual(basis.pivots, target)
    bits = max(c.index for c in rows) + 1
    low = (1 << bits) - 1
    moves = []
    for c in rows:
        if not c.flag & selected:
            residue, pivots = _residual(basis.pivots, c.delta)
            moves.append(_Edge(c.start, c.end, (residue << bits) | pivots,
                               c.price, c.index, c.flag))
    _, cut = _split(moves)
    limit = min(16_384, 1 << (5 + (deficit + 1) // 2))
    table = {}
    for _, packed, mask in _cheap_paths(moves[:cut], limit):
        table.setdefault(packed >> bits, []).append(mask ^ (packed & low))
    remaining = 4096
    for _, packed, mask in _cheap_paths(moves[cut:], limit):
        for left in table.get(need ^ (packed >> bits), ()):
            consider(point ^ left ^ mask ^ (packed & low))
            remaining -= 1
            if not remaining:
                return


def _linear(rows, target, rank, incumbent=None, *, first_only=False):
    """Try compatible bases. Repair a residual with one or two other columns."""
    conflicts = _conflicts(rows)
    prices = [0] * len(conflicts)
    for c in rows:
        prices[c.index] = c.price
    best = incumbent

    def consider(mask):
        nonlocal best
        cost = 0
        for i in _indices(mask):
            if conflicts[i] & mask:
                return False
            cost += prices[i]
            if best is not None and cost > best[0]:
                return False
        candidate = cost, mask
        if best is None or candidate < best:
            best = candidate
            return True
        return False

    cheap = sorted(rows, key=lambda c: (c.price, c.end, c.start))
    rng = Random(880571)
    trials = 1 if first_only else max(2, min(18, 360_000 // (rank * len(rows))))
    seen = set()
    strongest = None
    for trial in range(trials):
        if trial == 0:
            order = cheap
        elif trial == 1:
            order = sorted(rows, key=lambda c: (c.end, c.price, -c.start))
        elif trial % 2:
            order = rows.copy()
            rng.shuffle(order)
        else:
            order = sorted(rows, key=lambda c: c.price * (1_677_722 + rng.getrandbits(24)))
        base, selected = _basis(order, conflicts, rank)
        if selected in seen:
            continue
        seen.add(selected)
        need, point = _residual(base.pivots, target)
        if not need:
            consider(point)
        if first_only:
            break
        if strongest is None or base.rank > strongest[0].rank:
            strongest = base, selected

        prior = {}
        # A nonbasis edge and its pivot expansion change only the residual.
        # Pair complementary residuals, validating all actual overlaps.
        remaining = max(256, min(2400, 52_000 // rank))
        for c in cheap:
            if c.flag & selected:
                continue
            if best is not None and c.price >= best[0]:
                break
            residue, pivots = _residual(base.pivots, c.delta)
            move = pivots ^ c.flag
            if residue == need:
                candidate = point ^ move
                if consider(candidate) and not need:
                    point = candidate
            if remaining:
                for other in prior.get(residue ^ need, ()):
                    if not remaining:
                        break
                    remaining -= 1
                    candidate = point ^ move ^ other
                    if consider(candidate) and not need:
                        point = candidate
            prior.setdefault(residue, []).append(move)
    if best is None and strongest is not None and rank > 32:
        best = _grouped(rows, target, rank)
        basis, selected = strongest
        deficit = rank - basis.rank
        if best is None and 1 <= deficit <= 28:
            _fill(rows, basis, selected, target, deficit, consider)
    return best


def _restricted(rows, target, rank):
    """Exact search on the largest cheap prefix that fits a smaller work budget."""
    limit = min(_HALF, 1 << min(17, (rank + 1) // 2 + 2))
    order = sorted(rows, key=lambda c: (c.price, c.end, c.start))
    low, high = 0, len(rows)
    while low + 1 < high:
        m = (low + high) // 2
        trial = sorted(order[:m], key=lambda c: c.start)
        if _split(trial)[0] <= limit:
            low = m
        else:
            high = m
    subset = sorted(order[:low], key=lambda c: c.start)
    return _join(subset, _split(subset)[1], target)


def _solve(rows, target):
    if not rows:
        return None
    basis = BinaryBasis()
    for c in rows:
        basis.add(c.delta, c.index)
    rest, mask = basis.reduce(target)
    if rest:
        return None
    if basis.rank == len(rows):
        # Only one subset can work, even before imposing the intervals.
        end = None
        for c in rows:
            if c.flag & mask:
                if end is not None and c.start < end:
                    return None
                end = c.end
        return mask
    small = _small(rows, target)
    if small is not None and small[0] < sum(sorted(c.price for c in rows)[:3]):
        return small[1]
    if len(rows) * (1 << basis.rank) <= _CELLS:
        best = _dynamic(rows, target)
    elif len(rows) * (1 << (len(rows) - basis.rank)) <= 2_000_000:
        best = _coset(rows, basis, mask)
    else:
        paths, cut = _split(rows)
        if paths <= _HALF:
            best = _join(rows, cut, target)
        else:
            best = _linear(rows, target, basis.rank, small)
            # Price-ordered subsets help when several dimensions must come
            # from mutually exclusive options. Avoid that work in easy cases.
            if basis.rank <= 27 and (best is None or
                                     len({c.start for c in rows}) < basis.rank):
                cheap = _cheap_join(rows, target, basis.rank)
                if cheap is not None and (best is None or cheap < best):
                    best = cheap
            if basis.rank <= 32:
                cheap = _restricted(rows, target, basis.rank)
                if cheap is not None and (best is None or cheap < best):
                    best = cheap
    return None if best is None else best[1]


def select(choices: Sequence[Choice], target: int, width: int) -> tuple[int, ...] | None:
    """Select original indices by cost, or return None on failure.

    The XOR uses only the low 'width' bits of each contribution. Small
    systems are solved exactly. For large systems a bounded search can
    miss a cheaper solution or fail to find any feasible one.
    """
    if (type(width) is not int or width < 0 or type(target) is not int
            or target < 0 or target.bit_length() > width):
        raise ValueError("invalid width or target")
    if target == 0:
        return ()
    width = min(width, max((c.delta.bit_length() for c in choices), default=0))
    if target.bit_length() > width:
        return None
    rows = _edges(choices, width)
    mask = _solve(rows, target)
    if mask is None:
        return None
    answer = tuple(sorted(_indices(mask)))
    value = 0
    end = None
    for i in sorted(answer, key=lambda j: choices[j].start):
        c = choices[i]
        if end is not None and c.start < end:
            raise ArithmeticError("selector returned overlapping edits")
        end = c.end
        value ^= c.delta
    if (value & ((1 << width) - 1)) != target:
        raise ArithmeticError("selector returned an inconsistent sum")
    return answer
