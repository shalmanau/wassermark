"""Experimental R9c. The public abstention zone of R9b becomes ONE list test.

No fallback after a key has been consulted. See research/geo_fuzzy/R9C_PLAN.md.
Unlike a fixed single threshold, decisions need not be nested when a second
message passes at .01. Always call decide at the requested level.
"""
from __future__ import annotations

from dataclasses import dataclass

from . import cities as c, geo_fuzzy as f
from .combined import CombinedResult
from .daylight_reader import CautiousReader, DaylightCosts
from .event_reader import UniversalReader, structured


@dataclass(frozen=True)
class FuzzyScores:
    """Candidates priced by the union bound of S31-F. No key-dependent route."""
    candidates: tuple[c.CityResult, ...]

    def decide(self, alpha=.001, *, rule="support"):
        if alpha not in (.001,.01) or rule!="support":
            raise ValueError("Choose .001 or .01 and the support rule")
        accepted=[z for z in self.candidates if z.p<=alpha]
        if not accepted:
            return CombinedResult(False,0,None,1.,"outside",())
        if len(accepted)>1:
            return CombinedResult(False,0,None,1.,"conflict",("daylight",))
        hit=accepted[0]
        return CombinedResult(True,hit.bits,hit.value,hit.p,
                              "payload" if hit.bits else "presence",("daylight",))


class FuzzyReader(CautiousReader):
    """Same input, key and detect API as CautiousReader (R9b).

    Only the new route returns FuzzyScores instead of JointScores. Consumers
    should use evaluate(text).decide(alpha), not inspect a branch's .costs.
    """

    def evaluate(self,text):
        request=self.select(text)
        if request is None:
            return UniversalReader.evaluate(self,text)
        exact,fee=request
        if fee:
            return structured(DaylightCosts(0.,0.,0.,0.,fee),
                              self.cities.read(exact,alpha=fee),"daylight")
        terms={t for t in c.TOKENS.findall(c.normalize(text)) if len(t)>=4}
        votes=f.pool(terms,"weighted")
        modes=f.widths(exact)
        return FuzzyScores(tuple(
            z for mode in modes for z in f.options(self.cities,mode,votes,len(modes))
            if z.p<=.01))
