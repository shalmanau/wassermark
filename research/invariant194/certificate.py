"""Count certified deletion patterns in marked prose, without Monte Carlo.

The output concerns one specified decoder, never a union of several profiles.
Positions are sampled uniformly without replacement, not by linguistic salience.
See CERTIFICATE.md for the argument and the treatment of removed groups.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import comb

from wassermark.meaning_text import _pieces


@dataclass(frozen=True)
class Certificate:
    total: tuple[int, ...]
    unchanged: tuple[int, ...]
    corrected: tuple[int, ...]
    disappeared: tuple[int, ...]

    @property
    def counts(self):
        return tuple(
            a + b + c
            for a, b, c in zip(self.unchanged, self.corrected, self.disappeared, strict=True)
        )

    @property
    def fractions(self):
        return tuple(x / y for x, y in zip(self.counts, self.total, strict=True))


def _stays(tokens, edge, bits, k, *, exact):
    """Polynomial of nonempty paths. Include both virtual sentence endpoints."""
    m = len(tokens)
    k = min(m, k)
    mask = (1 << bits) - 1
    nodes = ("", *tokens, "")
    prefix = [0]
    for a, b in zip(nodes, nodes[1:]):
        prefix.append(prefix[-1] ^ (edge(a, b) & mask))
    states = [[{} for _ in range(k + 1)] for _ in nodes]
    states[0][0][0] = 1
    for j in range(1, m + 2):
        for gap in range(min(j - 1, k) + 1):
            i = j - gap - 1
            if gap == m:  # no retained word. A separate decoder check is required.
                continue
            delta = (prefix[i] ^ prefix[j] ^ edge(nodes[i], nodes[j])) & mask if gap else 0
            if delta and not exact:
                continue
            for d in range(min(k - gap, max(0, i - 1)) + 1):
                dest = states[j][d + gap]
                for previous, count in states[i][d].items():
                    x = previous ^ delta
                    dest[x] = dest.get(x, 0) + count
    return tuple(s.get(0, 0) for s in states[-1])


def _groups(profile):
    p = profile.p
    if not profile.protected:
        yield 0, len(p.tokens)
        return
    first = 0
    for i, current in enumerate(p.groups):
        if current != p.groups[first]:
            yield first, i
            first = i
    if p.n:
        yield first, len(p.tokens)


def _proof(profile, k, bits, *, correct_one, missing):
    p = profile.p
    n = len(p.tokens)
    if type(k) is not int or not 0 <= k <= n or not n:
        raise ValueError("use a nonempty document and a feasible deletion count")
    if type(bits) is not int or bits < 1:
        raise ValueError("positive width required")
    if correct_one and bits > 8:
        raise ValueError("exact symbol distribution needs at most eight bits")

    def edge(a, b):
        return profile._links(a, (), b)

    clean = [1] + [0] * k
    changed = [0] * (k + 1)
    vanished = [0] * (k + 1)
    for idx, (start, end) in enumerate(_groups(profile)):
        length = end - start
        stay = _stays(p.tokens[start:end], edge, bits, k, exact=correct_one)
        absent = length <= k and length < n and missing(idx, start, end)
        a = [0] * (k + 1)
        b = [0] * (k + 1)
        c = [0] * (k + 1)
        for d, keeps in enumerate(stay):
            other = comb(length, d) - keeps if correct_one and d < length else 0
            for z in range(k + 1 - d):
                a[z + d] += clean[z] * keeps
                b[z + d] += changed[z] * keeps + clean[z] * other
                c[z + d] += vanished[z] * keeps
                if absent and d == length:
                    c[z + d] += clean[z]
        clean, changed, vanished = a, b, c
    total = tuple(comb(n, x) for x in range(k + 1))
    result = Certificate(total, tuple(clean), tuple(changed), tuple(vanished))
    if any(v > total[d] for d, v in enumerate(result.counts)):
        raise ArithmeticError("overlapping certificate categories")
    return result


def compact(text, k, width, factory=None):
    """Certify low-bit equality for I/J or the ungrouped word-pair profile."""
    if factory is None:
        from wassermark.meaning_invariant import Invariant

        factory = Invariant
    p = _pieces(text)
    profile = factory(p)
    before = profile.value()

    def missing(idx, start, end):
        # The number of groups and every following coefficient may have changed.
        candidate = text[: p.starts[start]] + text[p.ends[end - 1] :]
        after = factory(_pieces(candidate)).value()
        return (before ^ after) & ((1 << width) - 1) == 0

    return _proof(profile, k, width, correct_one=False, missing=missing)


def spread(text, k, bits, *, guard=10, b=5, sync=True):
    """Certify an initially clean fixed-width P record, respecting read priority."""
    from wassermark.meaning_spread import LinkProfile, read_fixed

    p = _pieces(text)
    found = read_fixed(text, bits, guard, b, sync=sync)
    if not found or found.repair != "clean":
        raise ValueError("expected an uncorrected P record")
    profile = LinkProfile(p, b)

    def missing(idx, start, end):
        candidate = text[: p.starts[start]] + text[p.ends[end - 1] :]
        got = read_fixed(candidate, bits, guard, b, sync=sync)
        return bool(got and got.data == found.data)

    return _proof(profile, k, b, correct_one=True, missing=missing)


def orbit(text, k, bits, *, guard=9):
    """Certify M corrections, including loss of any one entire group."""
    from wassermark.meaning_orbit import BITS, Channel, Local

    found = Channel(bits, guard).read(text)
    if not found or found[1]:
        raise ValueError("expected an uncorrected M record")
    profile = Local(_pieces(text))
    return _proof(profile, k, BITS, correct_one=True, missing=lambda *_: True)
