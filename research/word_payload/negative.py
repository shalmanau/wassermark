"""Fixed-key alarms of S7 on the reused unmarked B6 benchmark."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from wassermark.word_payload import WordPayload, PROFILES


def run(corpus, out):
    info = json.loads((Path(__file__).parents[1]/'false_positive'/'data.json').read_bytes())
    body = corpus.read_bytes()
    assert hashlib.sha256(body).hexdigest() == info['data_sha256']
    rows = [json.loads(row) for row in body.splitlines()]
    stats = []
    for alpha in PROFILES:
        for seed in [2027,2039,2053]:
            r = WordPayload(np.random.default_rng([72819,seed]).bytes(37), alpha=alpha)
            entry = dict(alpha=alpha, seed=seed, nominal=r.false_alarm)
            for name in info['groups']:
                hits = Counter()
                durations=[]
                for row in rows:
                    start=time.process_time_ns()
                    report = r.decode(row[name])
                    durations.append(time.process_time_ns()-start)
                    if report.detected:
                        hits[report.bits] += 1
                entry[name] = dict(n=len(rows), hits=sum(hits.values()), by_width=dict(hits),
                                      median_ms=float(np.median(durations)/1e6),
                                      p95_ms=float(np.percentile(durations,95)/1e6))
            stats.append(entry)
            print(alpha, seed, [entry[name]['hits'] for name in info['groups']], flush=True)
    out.write_text(json.dumps(dict(data=info['data_sha256'],groups=info['groups'],results=stats),
                              indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('corpus', type=Path)
    p.add_argument('out', type=Path)
    run(**vars(p.parse_args()))
