"""Experimental editorial prices based on past review rates by rule family.

The fixed estimates come from the S171 and S181 local panels. Reproduce
them with research.meaning_reviewcost.measure. No examples are loaded.
"""

from dataclasses import replace

from .meaning_pressure import Discourse
from .meaning_select import capacity, select


# Ten times the smoothed mean loss (0, 1, 4). The empty key is the global prior.
_COSTS = {
    "": 2.5151,
    "adjacent": 2.9518,
    "attribution": 2.0606,
    "attribution-amount": 1.3737,
    "attribution-former": 1.8316,
    "attribution-full": 1.8316,
    "attribution-media": 1.8316,
    "attribution-minimum": 1.4986,
    "attribution-position": 1.8316,
    "attribution-premier": 1.8316,
    "attribution-short": 2.6485,
    "attribution-title": 2.9427,
    "construction": 2.7991,
    "construction-additive-intro": 2.4881,
    "construction-approximate": 2.4881,
    "construction-cause": 2.4881,
    "construction-complement-full": 3.2393,
    "construction-legal-basis": 2.2393,
    "construction-local-cause": 2.4881,
    "construction-local-example": 2.4881,
    "construction-local-year-case": 2.2393,
    "construction-part-after": 7.2393,
    "construction-year-case": 1.5995,
    "dense": 0.9822,
    "dense-ago": 0.8731,
    "dense-alternative": 1.3737,
    "dense-among": 0.7858,
    "dense-completion": 0.7143,
    "dense-concession": 0.7858,
    "dense-consequence": 0.7143,
    "dense-country": 0.7858,
    "dense-during": 0.8731,
    "dense-elapsed": 0.8731,
    "dense-event": 1.2755,
    "dense-immediately": 0.7858,
    "dense-near": 0.8731,
    "dense-nominal": 0.5238,
    "dense-noun": 0.4911,
    "dense-others": 0.7143,
    "dense-principal": 0.7143,
    "dense-reference": 0.8929,
    "dense-source": 0.8731,
    "dense-spouse": 0.7858,
    "dense-verb": 0.7143,
    "flex": 6.0241,
    "flex-aside": 5.2903,
    "flex-calendar-front": 8.8193,
    "flex-calendar-medial": 5.3548,
    "flex-date-location": 4.8193,
    "flex-frame-front": 5.2903,
    "flex-frame-subject": 6.1233,
    "flex-frame-tail": 6.5161,
    "flex-gerund-after": 5.3548,
    "flex-group-ADJ": 4.0756,
    "flex-group-LAT": 5.3548,
    "flex-group-NOUN": 7.0385,
    "flex-group-PROPN": 6.1044,
    "flex-post-adv": 4.8193,
    "flex-time-final": 5.3548,
    "flex-time-place": 5.8193,
    "flex-time-postverb": 15.1680,
    "flex-time-subject-adv": 5.2129,
    "flex-time-subject-date": 5.7419,
    "flex-time-subject-short": 4.8494,
    "forms": 1.6736,
    "forms-additive": 2.0868,
    "forms-alternative": 1.4876,
    "forms-analytical": 2.0868,
    "forms-approx": 1.1157,
    "forms-before": 1.4876,
    "forms-bound": 1.5592,
    "forms-causal": 1.3758,
    "forms-century": 0.8368,
    "forms-comparison": 0.8926,
    "forms-concession": 1.4876,
    "forms-contrast": 1.0299,
    "forms-copula": 1.4876,
    "forms-count": 3.5592,
    "forms-cycle": 1.1157,
    "forms-definition": 1.4876,
    "forms-degree-bound": 4.1068,
    "forms-duration": 1.1157,
    "forms-earlier": 1.9491,
    "forms-effect": 1.3389,
    "forms-elliptic": 0.8926,
    "forms-event": 0.9563,
    "forms-example": 1.2172,
    "forms-factor": 1.4876,
    "forms-first": 1.4876,
    "forms-focus": 1.0299,
    "forms-frequency": 1.4876,
    "forms-goal": 2.5684,
    "forms-including": 1.0299,
    "forms-joint": 1.2172,
    "forms-later": 0.8368,
    "forms-mainly": 1.2172,
    "forms-means": 1.3389,
    "forms-membership": 1.3389,
    "forms-more": 0.6694,
    "forms-next": 2.3389,
    "forms-onset": 1.2172,
    "forms-participle": 5.3389,
    "forms-period": 1.4876,
    "forms-place": 7.9530,
    "forms-relative": 2.5523,
    "forms-repeat": 5.2421,
    "forms-sequence": 1.3758,
    "forms-soon": 1.1157,
    "forms-source": 1.1157,
    "forms-superlative": 0.7876,
    "forms-temporal": 1.7991,
    "forms-year-case": 0.3491,
    "inside": 2.7383,
    "reference": 2.8675,
    "reference-personal-full": 3.5293,
    "reference-personal-short": 2.7450,
    "substitute": 1.6988,
    "values": 1.3122,
    "values-calendar": 1.0498,
    "values-count": 0.9544,
    "values-decade": 0.6999,
    "values-elapsed": 0.9544,
    "values-scale": 0.7498,
    "values-span": 1.1664,
}


def family(kind: str) -> str:
    """Strip the target lemma or the number of items when encoded in a rule name."""
    if kind.startswith(("dense-noun-", "dense-verb-")):
        return "-".join(kind.split("-", 2)[:2])
    if kind.startswith("flex-group-"):
        return kind.rstrip("0123456789")
    return kind


def surcharge(kind: str, costs=_COSTS) -> float:
    key = family(kind)
    return costs.get(key, costs.get(key.partition("-")[0], costs[""]))


class ReviewCost(Discourse):
    """Keep all earlier candidates and try one extra search with review costs."""

    def __init__(self, text):
        super().__init__(text)
        # Style.search calls self.price to decide whether to stop. Use the
        # original scorer for its whole search, sharing the local feature cache.
        self._previous = Discourse(text)
        self.local = self._previous.local

    def price(self, chosen):
        return round(super().price(chosen) + sum(surcharge(e.kind) for e in chosen), 4)

    def search(self, choices, variants, target, width, *, tries=3):
        if not target or capacity(choices) + 5 < width:
            return
        seen = set()
        for candidate in self._previous.search(choices, variants, target, width, tries=tries):
            seen.add(candidate)
            yield candidate
        weights = [
            replace(c, cost=round(c.cost + self.local(e) + surcharge(e.kind), 4))
            for c, e in zip(choices, variants, strict=True)
        ]
        picks = select(weights, target, width)
        if picks:
            chosen = tuple(sorted((variants[i] for i in picks), key=lambda e: e.start))
            if chosen not in seen:
                yield chosen
