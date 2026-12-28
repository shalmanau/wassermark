"""Fresh uniform offsets, arbitrary deterministic observed symbols, no text data."""
import argparse
import json
from pathlib import Path
from random import Random

from scipy.stats import binomtest

from .reader import Sync


def run(output, count=50000):
    seed = 541179
    rng = Random(seed)
    key = rng.randbytes(38)
    reports = []
    for mode in ("one", "two"):
        for alpha in (.001, .01):
            r = Sync(key, protection=mode, alpha=alpha)
            seq = tuple((13*i+7) % 32 for i in range(21))
            allowed = r.hypotheses(len(seq))
            assert all(allowed)
            labels = [r._scan(seq, allowed, rng.getrandbits(r.base.long)) for _ in range(count)]
            hits = sum(x >= 0 for x in labels)
            bound = r._mass(len(seq))
            ci = list(binomtest(hits,count).proportion_ci())
            p = binomtest(hits, count, bound, alternative="greater").pvalue
            reports.append(dict(mode=mode, alpha=alpha, n=count, hits=hits,
                                ambiguous=labels.count(-2), rate=hits/count,
                                interval=ci, upper_bound=bound, p_above_bound=p))
            print(mode, alpha, hits, count, round(bound, 7), p, flush=True)
    output.write_text(json.dumps(dict(seed=seed, results=reports),indent=2)+"\n")
    if min(row["p_above_bound"] for row in reports) < .05/4:
        raise ArithmeticError("unexpected simulated rejection rate")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    run(**vars(p.parse_args()))
