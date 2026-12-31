"""Global editorial costs. No document text is kept between calls."""

from collections import Counter
from dataclasses import replace
from functools import lru_cache

from .meaning_select import capacity, select
from .meaning_text import words


def _effect(text, edit, lemma):
    def pattern(s):
        return Counter(lemma(w) for w in words(s) if not w.isdigit())

    a = pattern(text[edit.start : edit.end])
    b = pattern(edit.text)
    lost, added = tuple(sorted((a - b).elements())), tuple(sorted((b - a).elements()))
    if not (lost or added):
        return None
    return tuple(sorted((lost, added)))


class Style:
    """Prices for repeated substitution families and short-range crowding."""

    def __init__(self, text):
        from .meaning_syntax import _morphology

        try:
            morph = _morphology()
        except (RuntimeError, ImportError):
            morph = None

        @lru_cache(maxsize=2048)
        def lemma(w):
            if morph is None or len(w) < 4:
                return w
            m = morph.parse(w)[0]
            return m.normal_form if m.is_known else w

        self._lemma = lemma
        self.effect = lru_cache(None)(lambda edit: _effect(text, edit, lemma))

    def penalty(self, chosen):
        impact = Counter(self.effect(e) for e in chosen)
        impact.pop(None, None)
        pressure = Counter()
        for e in chosen:
            k = impact[self.effect(e)]
            if e.cost >= 5:
                pressure[e] += 3.5
            if k >= 2:
                pressure[e] += (min(5, k - 1) ** 2) * (1.2 if k == 2 else 1.6) / k
        # Word order repeats are less visible. Charge only for constructing
        # a long series of similar sentences, not every ordinary movement.
        for mode, k in Counter(e.kind for e in chosen if e.kind.startswith("flex-time")).items():
            if k > 2:
                for e in chosen:
                    if e.kind == mode:
                        pressure[e] += (k - 2) ** 2 * 0.9 / k
        for a, b in zip(chosen, chosen[1:]):
            gap = b.start - a.end
            if gap < 70:
                charge = 1.6 if gap < 24 else 0.4
                if self.effect(a) is not None and self.effect(a) == self.effect(b):
                    charge += 3.0
                pressure[a] += charge * 0.5
                pressure[b] += charge * 0.5
        return pressure

    def price(self, chosen):
        return round(sum(e.cost for e in chosen) + sum(self.penalty(chosen).values()), 4)

    def revise(self, choices, variants, chosen, iteration):
        prices = self.penalty(chosen)
        type_cost = Counter()
        for e, delta in prices.items():
            family = self.effect(e)
            if family is not None:
                type_cost[family] = max(type_cost[family], delta)
        edited = set(chosen)
        reweighted = []
        for c, e in zip(choices, variants):
            f = self.effect(e)
            extra = (1.1 + 0.6 * iteration) * max(prices[e], type_cost[f] * 0.4)
            if e in edited:
                extra += 0.25 * e.cost
            reweighted.append(replace(c, cost=round(c.cost + extra, 4)))
        return reweighted

    def search(self, choices, variants, target, width, *, tries=3):
        """Generate edit sets under successive price updates, with the original first."""
        if not target or capacity(choices) + 5 < width:
            return
        candidate = list(choices)
        seen = set()
        for i in range(tries + 1):
            picks = select(candidate, target, width)
            if not picks:
                break
            if picks in seen and i == tries:
                break
            changed = tuple(sorted((variants[j] for j in picks), key=lambda e: e.start))
            if picks not in seen:
                seen.add(picks)
                yield changed
            if i >= tries or width < 33 or self.price(changed) - sum(e.cost for e in changed) < 1.2:
                break
            candidate = self.revise(choices, variants, changed, i)


def _displacement(a, b):
    """Average number of word positions crossed, matching each occurrence once."""
    if a == b or Counter(a) != Counter(b):
        return 0.0
    positions = {}
    for i, t in reversed(tuple(enumerate(a))):
        positions.setdefault(t, []).append(i)
    return sum(abs(i - positions[t].pop()) for i, t in enumerate(b)) / len(a)


class Discourse(Style):
    """Score sentence openings, repeated themes, and interrupted verb groups.

    The new price only orders solutions. Try the earlier search too, so no
    otherwise attainable verified message is lost for lack of alternatives.
    """

    def __init__(self, text):
        from bisect import bisect_left

        from .meaning_text import _pieces

        super().__init__(text)
        self.baseline = Style(text)
        parts = _pieces(text)
        seq = parts.tokens
        starts = [i for i in range(len(seq)) if i == 0 or parts.groups[i - 1] != parts.groups[i]]
        self.first = lambda group: seq[starts[group]] if 0 <= group < len(starts) else ""
        self.lemma = self._lemma

        @lru_cache(maxsize=1024)
        def local(e):
            a = bisect_left(parts.starts, e.start)
            b = bisect_left(parts.starts, e.end)
            old, new = seq[a:b], words(e.text)
            if not old or not new:
                return 0.0
            topic = parts.groups[a]
            first = starts[topic] == a
            moved = _displacement(old, new)
            extra = 0.0
            if first and old[0] != new[0]:
                # Moving the subject to the beginning may create a repeated
                # opening or break a sequence of matching introductions.
                near = [self.first(topic - 1), self.first(topic + 1)]
                if new[0] in near:
                    extra += 2.8
                if old[0] in near and len(old[0]) > 1:
                    extra += 1.0
                if old[0].isdecimal() and any(x.isdecimal() for x in near):
                    extra += 2.0
            if moved:
                # The cost rises more when several words come between
                # the subject and the verb, particularly in long strands.
                extra += 0.22 * max(0.0, moved - 1.0)
                if e.kind.startswith(("flex-time", "flex-frame", "flex-calendar", "structure-")):
                    extra += 1.5 + 0.55 * moved + 0.22 * max(0, len(new) - 4)
                    if first and old[0] != new[0]:
                        extra += 1.0
            near = seq[max(0, a - 22) : a] + seq[b : b + 22]
            added = Counter(new) - Counter(old)
            if added or new[0] != old[0]:
                # Compare the new boundary with the old one; don't charge for
                # repetition already present in the input.
                for k, context in ((0, seq[max(0, a - 5) : a]), (-1, seq[b : b + 5])):
                    token = new[k]
                    if (
                        old[k] != token
                        and len(token) >= 4
                        and self.lemma(token) in map(self.lemma, context)
                    ):
                        extra += 3.2
                extra += min(3.0, sum(1.1 for t in added if t in near and len(t) >= 4))
            extra += 0.7 * max(0, len(new) - len(old))
            if len(new) > len(old) and len(old) == 1 and len(new) >= 3:
                extra += 0.8
            return round(extra, 3)

        self.local = local

    def price(self, chosen):
        return round(super().price(chosen) + sum(self.local(e) for e in chosen), 4)

    def search(self, choices, variants, target, width, *, tries=3):
        seen = set()
        for candidate in self.baseline.search(choices, variants, target, width, tries=tries):
            seen.add(candidate)
            yield candidate
        if not target or capacity(choices) + 5 < width:
            return
        weights = [
            replace(c, cost=round(c.cost + self.local(e), 4))
            for c, e in zip(choices, variants, strict=True)
        ]
        if weights == choices:
            return
        for candidate in super().search(weights, variants, target, width, tries=tries):
            if candidate not in seen:
                yield candidate
