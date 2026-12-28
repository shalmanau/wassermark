"""Blinded review of one fixed-key mixed answer and one intact answer per prompt."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from research.content.news import private
from research.prose_context.prepare import write_json

from .corpus import answers, blend, spans
from .design import SEEDS, controls, fixed
from .fields import directions, select
from .prepare import Cache


def make(root, directory, output):
    cache = Cache(directory)
    seed = SEEDS[0]
    pairs = []
    for i, pair in answers(root):
        d = directions(cache.candidates(pair))
        m = len(d)
        _, whole, coins = controls(i, seed, m)
        ordinary = pair[int(whole[0])].clean
        path = select(d, fixed(seed, m), coins[0])
        marked = blend(spans(pair, 'clean'), path)
        for label, row in [('mix', marked), ('whole', ordinary)]:
            pairs.append((i, label, ' '.join(row)))
    public, confidential = [], []
    for k, j in enumerate(np.random.default_rng(57304).permutation(len(pairs))):
        i, label, text = pairs[j]
        public.append(dict(id=k, text=text))
        confidential.append(dict(id=k, prompt=i, channel=label))
    write_json(private(output)/'review.json', public)
    write_json(output/'labels.json', confidential)


def summary(path):
    labels = json.loads((path/'labels.json').read_text())
    grades = json.loads((path/'grades.json').read_text())
    if sorted(x['id'] for x in grades) != list(range(len(labels))):
        raise ValueError('incomplete grades')
    out = {'mix': [], 'whole': []}
    for grade in sorted(grades, key=lambda x: x['id']):
        j = grade['id']
        flags = {k: grade[k] for k in ('coherent', 'repeat', 'contradiction')}
        if any(type(x) is not bool for x in flags.values()):
            raise ValueError('expected boolean review flags')
        ok = flags['coherent'] and not (flags['repeat'] or flags['contradiction'])
        label = labels[j]
        if label['id'] != j:
            raise ValueError('mismatched labels')
        out[label['channel']].append(dict(id=j, prompt=label['prompt'], **flags, ok=ok))
    return out


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('output', type=Path)
    p.add_argument('--root', type=Path)
    p.add_argument('--directory', type=Path)
    p.add_argument('--summary', type=Path)
    args = p.parse_args()
    if args.summary:
        write_json(args.summary, summary(args.output))
    else:
        make(args.root, args.directory, args.output)
