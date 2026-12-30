"""Reconstruct a frozen S97 evaluation article and print its visible text alone."""
import argparse
import hashlib
import json
from pathlib import Path

from .data import PROJECT, sources
from .solver import surface


def selected(corpus, report, key, *, depth=None, bits=8, seed=2027, value=0):
    rows = sources(corpus)[key]
    data = json.loads(report.read_text())
    if depth is None:
        sample = data['samples'][key]
        text = surface(rows, sample['code'])
        assert hashlib.sha256(text.encode()).hexdigest() == sample['sha256']
        return text
    # S97-J and S97-J2 store only the pre-selected variant IDs for each attempt.
    candidates = [r for r in data['records'] if (r['id'],r['seed'],r['bits'],r['depth'])
                  == (key,seed,bits,depth) and r['mode']=='safe']
    if len(candidates)!=1 or not 0<=value<1<<bits:
        raise ValueError('Unknown research setting')
    code = candidates[0]['masks'][value]
    if code<0:
        raise ValueError('The sender abstained on this setting')
    return surface(rows,code)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('corpus', type=Path)
    parser.add_argument('key')
    parser.add_argument('--report', type=Path, default=PROJECT/'known.json')
    parser.add_argument('--depth',type=int)
    parser.add_argument('--bits',type=int,default=8)
    parser.add_argument('--seed',type=int,default=2027)
    parser.add_argument('--value',type=int,default=0)
    args = parser.parse_args()
    print(selected(args.corpus, args.report, args.key, depth=args.depth, bits=args.bits,
                   seed=args.seed, value=args.value))
