"""Blind a pre-specified 1/16 systematic subsample of the two SciQ pilots."""
import argparse
import json
from pathlib import Path
import numpy as np
from .blind import questions,summarize


def subset(path,seed):
    rows=[]
    for f in sorted(path.glob('*.jsonl')):
        items=[json.loads(line) for line in f.read_text().splitlines()]
        if len(items)!=384:
            raise ValueError('incomplete pilot')
        rows.extend((f.stem, r) for r in items[::16])
    if len(rows)!=48 or len({r['source'] for _,r in rows})!=24:
        raise ValueError('expected 24 pairs')
    return [rows[i] for i in np.random.default_rng(seed).permutation(len(rows))]


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('path',type=Path)
    p.add_argument('--seed',type=int,required=True)
    p.add_argument('--ratings',type=Path)
    a=p.parse_args()
    rows=subset(a.path,a.seed)
    if a.ratings:
        print(json.dumps(summarize(rows,json.loads(a.ratings.read_text())),indent=2,ensure_ascii=False))
    else:
        questions(rows)
