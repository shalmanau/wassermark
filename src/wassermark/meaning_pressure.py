"""Global editorial costs. No document text is kept between calls."""

from collections import Counter
from dataclasses import replace
from functools import lru_cache

from .meaning_text import words
from .meaning_select import capacity, select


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
