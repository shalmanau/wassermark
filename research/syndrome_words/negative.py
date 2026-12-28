"""Known, unmarked HC3 sanity check with multiple reused research keys."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from scipy.stats import binomtest

from .pilot import reader, SEEDS

CONFIG = [("s8", "one", .01), ("s8", "one", .001), ("s8", "two", .001),
          ("s7", "guard", .001), ("s7", "two", .001)]


def run(corpus, out, *, configs=CONFIG, make_reader=reader):
    info = json.loads((Path(__file__).parents[1]/"false_positive"/"data.json").read_bytes())
    raw = corpus.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == info["data_sha256"]
    rows = [json.loads(row) for row in raw.splitlines()]
    stats = []
    m = len(configs)*len(SEEDS)*len(info["groups"])
    for family, mode, alpha in configs:
        group_hits = []
        for seed in SEEDS:
            key = np.random.default_rng([72819,seed]).bytes(39)
            start = time.process_time_ns()
            codec = make_reader(family, mode, alpha, key)
            init = (time.process_time_ns()-start)/1e6
            entry = dict(family=family, mode=mode, alpha=alpha, seed=seed, nominal=codec.false_alarm,
                         init_ms=init)
            for name in info["groups"]:
                widths, durations = Counter(), []
                for row in rows:
                    start = time.process_time_ns()
                    report = codec.decode(row[name])
                    durations.append(time.process_time_ns()-start)
                    if report.detected:
                        widths[report.bits] += 1
                hits, n = widths.total(), len(rows)
                group_hits.append(hits)
                up = binomtest(hits,n,alpha,alternative="greater").pvalue
                entry[name] = dict(n=n, hits=hits, by_width=dict(widths),
                          interval=list(binomtest(hits,n).proportion_ci()),
                          p_above_alpha=up, bonferroni=min(1., m*up),
                          median_ms=float(np.median(durations)/1e6),
                          p95_ms=float(np.percentile(durations,95)/1e6))
            stats.append(entry)
        print(family, mode, alpha, sum(group_hits), group_hits, flush=True)
    out.write_text(json.dumps(dict(data=info["data_sha256"],groups=info["groups"],results=stats),
                              indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("corpus", type=Path)
    p.add_argument("out", type=Path)
    run(**vars(p.parse_args()))
