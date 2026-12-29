"""Fresh independent school problems for three fixed keys, no template tuning."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import time

import numpy as np
from scipy.stats import binomtest

from wassermark import paired_examples as base
from .experiment import render
from .reader import possible


def run():
    start = time.process_time()
    rng = np.random.default_rng(631898)
    keys = {k:base.key(k) for k in range(631611,631614)}
    cases = {k:Counter() for k in keys}
    hist, feasible = Counter(), Counter()
    for d in range(len(base.DOMAINS)):
        for i, index in enumerate(rng.integers(base.P,size=12000)):
            tag = "clean" if i<6000 else "omit_steps"
            text = render(d,base.unrank(int(index)),tag)
            rows = possible(base.facts_from(text))
            if any(row is None for row in rows) or int(index) not in rows[d]:
                raise ArithmeticError("missing true scenario")
            own = rows[d][int(index)]
            n = sum(v>=own for row in rows for v in row.values())
            hist[f"{tag}/{own}/{n}"] += 1
            # Diagnostic added after observing a difference between the two
            # thresholds. A false hit can occur BELOW the truth's score.
            available = [sum(v>=t for row in rows for v in row.values()) for t in (5,6,7)]
            for alpha in (.001,.01):
                k = max(n for n in available if n*base.L <= alpha*base.P)
                feasible[f"{tag}/{alpha}/{k}"] += 1
            for seed,fields in keys.items():
                answer = base.assess(rows, fields, alpha=.01)
                if answer.detected:
                    cases[seed][tag+"/1%"]+=1
                    cases[seed]["1%"]+=1
                    if answer.p<=.001:
                        cases[seed][tag+"/0.1%"]+=1
                        cases[seed]["0.1%"]+=1
    stats = {}
    for seed,counts in cases.items():
        stats[seed] = dict(counts=dict(counts), estimates={})
        for label in ("1%", "0.1%"):
            test = binomtest(counts[label],36000)
            ci = test.proportion_ci()
            stats[seed]["estimates"][label] = dict(
                k=counts[label],n=36000,rate=test.statistic,lo=ci.low,hi=ci.high)
        p = binomtest(counts["0.1%"],36000,p=.001,alternative="greater").pvalue
        stats[seed]["adjusted_p"]=min(1.,3*p)
    expected = {}
    u = base.L / base.P
    for alpha in (.001,.01):
        count = Counter()
        for key, n in feasible.items():
            tag, threshold, k = key.split("/")
            if float(threshold) == alpha:
                count[int(k)] += n
        assert sum(count.values()) == 36000
        expected[alpha] = {
            "lower": sum(n*k*u*(1-(k-1)*u) for k,n in count.items()),
            "upper": sum(n*k*u for k,n in count.items()),
        }
    return dict(observed=stats, classes=hist, eligible=feasible,
                fresh_key_expected=expected, cpu_s=time.process_time()-start)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path)
    opt = parser.parse_args()
    gate = json.loads((Path(__file__).parent/"results.json").read_text())["gate"]
    if not all(gate.values()):
        raise RuntimeError("paired screen did not pass")
    data = run()
    opt.out.write_text(json.dumps(data,indent=2,allow_nan=False)+"\n")
    print([x["estimates"]["0.1%"] for x in data["observed"].values()])
    print(data["classes"],data["cpu_s"])
