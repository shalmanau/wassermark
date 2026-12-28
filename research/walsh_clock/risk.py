"""Aggregate-only audit of existing T1-F outputs. Never expose text or individual IDs."""
from collections import Counter
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from scipy.special import gammaincc
from tokenizers import Tokenizer

from wassermark.clock_race import Classes, ClockRace
from wassermark.wordcode import words, MIN_WORDS


def compute(rows, race, common):
    frequent = set(c for c, n in common.items() if n >= 6)
    events = Counter()
    metrics = Counter()
    first, later, shared, rare = [], [], [], []
    for row in rows:
        hidden = Counter(c for t in row['ids'] if (c := race.classes.code(t)))
        hist = race.classes.histogram(row['text'])
        if (row['key'] != 3011 or row['tokens'] != len(row['ids'])
                or race.classes.tok.decode(row['ids']).strip().rstrip('\ufffd') != row['text']):
            raise ValueError('Different text or tokenizer')
        n = hist.total()
        overlap = (hidden & hist).total()
        metrics.update(dict(tokens=len(row['ids']), words=len(words(row['text'])),
                            decisions=row['decisions'], not_visible=row['decisions']-row['tokens'],
                            entropy_nats=row['entropy']*row['decisions'],
                            off_prefix=row['off_prefix'], neighbor_unknown=row['unavailable'],
                            raw_events=hidden.total(), canonical=n, matched=overlap,
                            types=len(hist), repeats=n-len(hist)))
        if row['arm'] == 'hist':
            if row['raced'] < hidden.total() or row['aligned'] < overlap:
                raise ValueError('Impossible count')
            metrics.update(dict(generated_events=row['raced'], hidden_events=row['raced']-hidden.total(),
                                aligned=row['aligned']))
        total_f = 0.
        for c, k in hist.items():
            for j in range(k):
                e = (c, j)
                events[e] += 1
                value = -math.log1p(-race.uniform(c, j))
                total_f += value
                (first if j == 0 else later).append(value)
                (shared if c in frequent else rare).append(value)
        total_raw = -math.fsum(math.log1p(-race.uniform(c, j))
                               for c, k in hidden.items() for j in range(k))
        p = gammaincc(n, total_f) if n else 1.
        old = gammaincc(hidden.total(), total_raw) if hidden else 1.
        q = len(words(row['text'])) >= MIN_WORDS
        metrics.update(dict(f=total_f, raw_f=total_raw, hits=int(q and p <= .01),
                            raw_hits=int(q and old <= .01), short=int(not q)))
    reduce = lambda x: dict(n=len(x), score=math.fsum(x), excess=math.fsum(x)-len(x))
    variance = sum(h*h for h in events.values())
    n = events.total()
    if not math.isclose(sum(first)+sum(later), metrics['f'], rel_tol=1.e-10):
        raise AssertionError('Unreconciled score')
    return dict(n=len(rows), totals=dict(metrics), n_frequent_classes=len(frequent),
                nats_per_decision=metrics['entropy_nats']/metrics['decisions'],
                repeated_fraction=metrics['repeats']/n, mean_f=metrics['f']/n,
                variance=variance, variance_inflation=variance/n,
                centered_over_null_sd=(metrics['f']-n)/math.sqrt(variance),
                first=reduce(first), later=reduce(later), frequent=reduce(shared),
                remaining=reduce(rare))


def main(args):
    tok = Tokenizer.from_file(str(args.tokenizer))
    race = ClockRace(Classes(tok), np.random.default_rng([8, 3011]).bytes(32))
    result = {}
    for family, expected in [('ar', 1), ('fast', 3)]:
        path = args.source/(family+'.jsonl')
        data = [json.loads(row) for row in path.read_text().splitlines()]
        by = {a:[r for r in data if r['arm'] == a] for a in ('plain', 'hist')}
        if any(len(rows) != 12 or len({r['source'] for r in rows}) != 12 for rows in by.values()):
            raise ValueError('Incomplete controls')
        common = Counter(c for r in by['plain'] for c in race.classes.histogram(r['text']))
        result[family] = {a:compute(rows, race, common) for a, rows in by.items()}
        result[family]['sha256'] = hashlib.sha256(path.read_bytes()).hexdigest()
        if result[family]['hist']['totals']['hits'] != expected:
            raise ValueError('Different detection count from T1-F')
    args.out.write_text(json.dumps(result, indent=2)+'\n')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('tokenizer', 'source', 'out'):
        p.add_argument(name, type=Path)
    main(p.parse_args())
