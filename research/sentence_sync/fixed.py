"""Sufficient condition for independent uniform symbols at fixed displacement."""
from collections import Counter
import json
from pathlib import Path

import numpy as np

from wassermark.word_payload import BinaryBasis
from .pilot import SEEDS, key
from .reader import Sync


def pair_ranks(k):
    r = Sync(k)
    n = r.cap
    ranks = []
    for j in range(n-1):
        a = BinaryBasis()
        for i in range(n):
            if i == j+1:
                continue
            for b in range(5):
                x = r.base.column(i,1 << b)
                if i == j:
                    x ^= r.base.column(i+1,1 << b)
                a.add(x,5*i+b)
        ranks.append(a.rank)
    return dict(width=r.base.long,ranks=ranks,full=ranks.count(r.base.long))


def check():
    rng = np.random.default_rng(85401)
    active = {s: pair_ranks(key(s)) for s in SEEDS}
    others = [pair_ranks(rng.bytes(39)[:38]) for _ in range(256)]
    hist = Counter(x["full"] for x in others)
    data = dict(synthetic_seed=85401, active=active, auxiliary_hist=hist, threshold=10,
                pass_count=sum(x["full"] >= 10 for x in [*active.values(), *others]))
    Path(__file__).with_suffix(".json").write_text(json.dumps(data,indent=2)+"\n")
    print(hist, data["pass_count"])


if __name__ == "__main__":
    check()
