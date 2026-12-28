"""Generate and freeze S6c EN selection before exposing any transformations."""
from __future__ import annotations

import argparse
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import time

import numpy as np

from wassermark.minilm import MiniLM
from .aliases import book, choices, fast_board, upper_count
from .author import realise
from .reader import costs, Evidence


SEEDS = (2027, 2039, 2053)
DRAW = 221741
STYLES = ('A', 'B')


class Memo:
    """Only reuse an exact canonical string; one ONNX call per distinct entry."""
    def __init__(self, encoder, size=32768):
        self.encode = lru_cache(maxsize=size)(encoder.encode)


def tasks():
    labels = np.random.default_rng(DRAW).choice(256, len(SEEDS)*8, replace=False)
    return [(SEEDS[i//8], int(label)) for i, label in enumerate(labels)]


def plans_for(seed, value):
    table = book(seed, 8)
    return table.own(value)


def candidate_texts(plans):
    return {style: [realise(x, style) for x in plans] for style in STYLES}


def evaluate(source, detector, reference=None):
    arrays = {}
    for style in STYLES:
        rows = [detector.read(text) for text in source[style]]
        for k in ('semantic', 'lex'):
            arrays[style+'_'+k] = np.stack([costs(r[k]) for r in rows])
            if reference is not None and style == 'A' and k == 'semantic':
                for i in range(2):
                    other = costs(reference.read(source[style][i])[k])
                    if not np.array_equal(other, arrays[style+'_'+k][i]):
                        raise ArithmeticError('LRU changed semantic score')
    return arrays


def grids_for(arrays):
    return {s: [fast_board(x) for x in arrays[s+'_semantic']] for s in STYLES}


def run(model, work):
    start = time.process_time()
    sanity = json.loads((work/'sanity.json').read_text())
    if not (sanity['max_standard'] <= 6. and sanity['max_error'] <= 1.e-9):
        raise ValueError('run alias_sanity first')
    raw = MiniLM(model)
    memo = Memo(raw)
    detector = Evidence(memo)
    reference = Evidence(raw)
    warm = time.process_time()
    groups = []
    arrays = []
    seen = set()
    for i, (seed, value) in enumerate(tasks()):
        before = time.process_time()
        plans = plans_for(seed, value)
        source = candidate_texts(plans)
        data = evaluate(source, detector, reference if i == 0 else None)
        grids = grids_for(data)
        mapping = choices(plans, [grids[s] for s in STYLES])
        upper = {s: [upper_count(grid, plan) for grid, plan in zip(grids[s], plans, strict=True)]
                 for s in STYLES}
        release = {f'{i}-{j}': source['A'][j] for j in sorted(set(mapping.values()))}
        groups.append(dict(seed=seed, short=value, long=value*257, plans=plans.tolist(),
                           selection=mapping, release=release, upper=upper,
                           cpu_s=time.process_time()-before))
        arrays.append(data)
        seen.update(tuple(p) for p in plans)
        print('frozen', i+1, len(groups), 'cost', round(time.process_time()-before, 2),
              'cumulative CPU', round(time.process_time()-start, 1), flush=True)
    pack = dict(protocol='c82a54f', cpu_s=time.process_time()-start, init_s=warm-start,
                draw=DRAW, cache=memo.encode.cache_info()._asdict(),
                distinct_true_plans=len(seen), groups=groups)
    np.savez(work/'author.npz', **{name: np.stack([x[name] for x in arrays]) for name in arrays[0]})
    dest = work/'chosen.json'
    dest.write_text(json.dumps(pack, indent=2)+'\n')
    print('sha256', hashlib.sha256(dest.read_bytes()).hexdigest())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model', type=Path)
    parser.add_argument('work', type=Path)
    run(**vars(parser.parse_args()))
