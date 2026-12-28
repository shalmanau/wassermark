"""Prespecified screening before decoding any CLINC test examples."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np

from wassermark.minilm import MiniLM
from .books import iid_probability
from .span_data import documents, partition
from .span_reader import SpanReader


def check(root, model, dest):
    start = time.process_time()
    parts, source = partition(root)
    reader = SpanReader(MiniLM(model), parts['train'])
    ready = time.process_time()
    singles = reader.singles(parts['val'])
    primary = singles['correct']/singles['total'] >= .70
    data = dict(protocol='7ed216b', singles=singles, source=source,
                passed_single=primary, setup_s=ready-start,
                singles_s=time.process_time()-ready, passed=False)
    print(singles, flush=True)
    if primary:
        details = []
        for i, row in enumerate(documents(parts['val'], False)):
            grid, timing = reader.read(row['Clean'])
            info = {}
            for name in ('Span', 'Max'):
                item = grid[name]
                info[name] = {str(b): iid_probability(item, b, .01, row['plan']).correct
                              if item is not None else 0. for b in (8,16)}
            details.append(dict(i=i, timing=timing, chance=info))
            print(i, 'CPU', round(time.process_time()-start,1), flush=True)
        means = {k: {b: float(np.mean([d['chance'][k][b] for d in details])) for b in ('8','16')}
                 for k in ('Span', 'Max')}
        passes = any(v['8'] >= .5 and v['16'] >= .2 for v in means.values())
        data.update(details=details, means=means, passed=passes)
        print(means, passes, flush=True)
    data['cpu_s'] = time.process_time()-start
    dest.write_text(json.dumps(data, indent=2, allow_nan=False)+'\n')


def verify(root):
    data = json.loads((root/'screen.json').read_text())
    if not data['passed'] or data['protocol'] != '7ed216b':
        raise ValueError('held-out stage not available, review the screening result')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('model', type=Path)
    parser.add_argument('dest', type=Path)
    check(**vars(parser.parse_args()))
