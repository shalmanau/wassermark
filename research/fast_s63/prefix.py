"""One-call S63-C prefix guard. No model invocation, randomness or key lookup."""
from __future__ import annotations

from functools import lru_cache
import math
import re


_WORD=re.compile("Ġ([A-Za-z]+)")


class PrefixGuard:
    """Only call with the immediate left neighbour from this very forward.

    Pass None on gaps. The remaining count includes the current candidate.
    A True response defers this candidate and the rest of the selected group.
    """
    def __init__(self,tokenizer,price=.01):
        if not math.isfinite(price) or price<=0:
            raise ValueError("invalid deferral price")
        self.price=price

        @lru_cache(maxsize=16384)
        def label(t):
            match=_WORD.fullmatch(tokenizer.id_to_token(t) or "")
            return match.group(1).lower() if match else None
        self.label=label

    def stop(self,previous,options,probs,remaining):
        if not 1<=remaining<=7:
            raise ValueError("remaining must count the current through last optional slots")
        if previous is None:
            return False
        label=self.label(int(previous))
        if label is None:
            return False
        # Avoid transferring candidates of later slots, and never query
        # the random key of this slot before the test has succeeded.
        threshold=self.price*remaining
        total=0.
        for t,p in zip(options,probs,strict=True):
            if self.label(int(t))==label:
                total+=float(p)
                if total>threshold:
                    return True
        return False
