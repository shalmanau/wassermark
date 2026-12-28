"""Independent uniform 16-bit labels and A-only plan selection. No rewrite access."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np

from wassermark.minilm import MiniLM
from .aliases import book, fast_board, upper_count
from .alias_prepare import Memo
from .author import realise, REQUEST
from .reader import costs, Evidence


SEEDS = (222701,222703,222707)
DRAW = 221881
PER_KEY = 32
N = PER_KEY*len(SEEDS)
EXT_SEED = 221883


def labels():
    return [int(i) for i in np.random.default_rng(DRAW).choice(65536, N, replace=False)]


def external_ids():
    rng = np.random.default_rng(EXT_SEED)
    values = []
    for i in range(len(SEEDS)):
        values.extend(map(int, i*PER_KEY+rng.choice(PER_KEY, 4, replace=False)))
    rng.shuffle(values)
    return values


def dump(path, obj):
    content = json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False)+'\n'
    path.write_text(content)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def author(reader, plans):
    texts = [realise(x, 'A') for x in plans]
    income = [reader.read(t) for t in texts]
    matrices = {f: np.stack([costs(r[f]) for r in income]) for f in ('semantic','lex')}
    ranks = [upper_count(fast_board(q), plan)
             for q, plan in zip(matrices['semantic'], plans, strict=True)]
    return texts, ranks, int(np.argmin(ranks)), matrices


def run(folder, model):
    if (folder/'peer'/'input.json').exists():
        raise ValueError('do not overwrite the submitted packet')
    folder.mkdir(exist_ok=True, parents=True)
    (folder/'peer').mkdir(exist_ok=True)
    start = time.process_time()
    memo = Memo(MiniLM(model))
    reader = Evidence(memo)
    initialized = time.process_time()
    cases, timing, grids = [None]*N, [], [None]*N
    values = labels()
    peer = external_ids()
    order = peer+[i for i in range(N) if i not in peer]
    for k,i in enumerate(order):
        seed = SEEDS[i//PER_KEY]
        value = values[i]
        plans = book(seed, 16).own(value)
        t = time.process_time()
        texts, ranks, slot, matrices = author(reader, plans)
        release = {str(j): texts[j] for j in sorted({0,slot})}
        cases[i] = dict(seed=seed, message=value, slot=slot, upper=ranks, release=release)
        grids[i] = matrices
        timing.append(dict(case=i, cpu_s=time.process_time()-t))
        if k+1 == len(peer):
            pack = dict(question=REQUEST, cases=[dict(id=j, text=cases[x]['release'][str(cases[x]['slot'])])
                                                  for j,x in enumerate(peer)])
            checksum = dump(folder/'peer'/'input.json', pack)
            print('peer sha256', checksum, flush=True)
        if k % 4 == 3:
            print('cases', k+1, 'CPU', round(time.process_time()-start,1), flush=True)
    np.savez(folder/'author.npz', **{f: np.stack([item[f] for item in grids])
                                     for f in ('semantic', 'lex')})
    table = dict(protocol='9599f93', seeds=SEEDS, sample=DRAW, cases=cases, peer=peer)
    digest = dump(folder/'frozen.json', table)
    dump(folder/'timing.json', dict(init_s=initialized-start, total_s=time.process_time()-start,
                                    cache=memo.encode.cache_info()._asdict(), per_case=timing))
    print('frozen sha256', digest)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument('model', type=Path)
    run(**vars(parser.parse_args()))
