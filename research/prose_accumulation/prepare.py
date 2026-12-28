"""Private C3 cache. No input strings, rewrites or embedding arrays are published."""
from __future__ import annotations

import argparse
from itertools import product
import json
from pathlib import Path
import time

import numpy as np
from tokenizers import Tokenizer

from research.content.geometry import unit
from research.content.news import private
from research.content.prepare import signature
from research.prose_context.prepare import digest, write_json
from wassermark.minilm import MiniLM, REVISION

from .corpus import HASHES, answers, blend, diagnostic, population, spans

VIEWS = ('clean', 'dipper', 'twice')
MODES = (*VIEWS, 'merge', 'split')
LIMIT = 2500


def observed(answer, mode):
    if mode in VIEWS:
        return getattr(answer, mode)
    return diagnostic(answer.clean, mode)


def scan(pair):
    m = len(pair[0].clean)
    items = set()
    length = max(m+1, 1)
    for x in pair:
        for mode in MODES:
            items.update(observed(x, mode))
    counts = {}
    for mode in VIEWS:
        mapping = spans(pair, mode)
        for option in (0, 1):
            if blend(mapping, (option,)*m) != getattr(pair[option], mode):
                raise ValueError('whole answer not reproduced')
        changed, empty = 0, 0
        for path in product((0, 1), repeat=m):
            row = blend(mapping, path)
            original = tuple(t for x, j in zip(mapping, path, strict=True) for t in x[j])
            changed += row != original
            empty += not row
            items.update(row)
            length = max(length, len(row))
        counts[mode] = dict(total=2**m, changed=changed, empty=empty)
    links = [list(x.links) for x in pair]
    return items, dict(max_rows=length, parser=counts, links=links,
                       lengths=[[len(observed(x, mode)) for mode in MODES] for x in pair])


def run(root, model, directory):
    private(directory)
    source = population(root)
    items, meta = set(), {}
    t = time.process_time()
    for i, pair in answers(root):
        tokens, info = scan(pair)
        items.update(tokens)
        meta[str(i)] = info
    items = sorted(items)
    elapsed = time.process_time()-t
    print('scan', len(items), round(elapsed, 2), 's CPU', flush=True)
    links = np.array([x['links'] for x in meta.values()])
    print('logged source suffix matches', links.sum(axis=0).tolist(), flush=True)
    if len(items) > LIMIT or not items or not all(items):
        raise ValueError('embedding scope exceeded or invalid')
    encoder = MiniLM(model)
    counter = Tokenizer.from_file(str(model/'tokenizer.json'))
    counter.no_truncation()
    t = time.process_time()
    vectors = []
    for pos, text in enumerate(items):
        vectors.append(unit(encoder.encode(text).astype(float)))
        if not (pos+1) % 200:
            print(pos+1, '/', len(items), round(time.process_time()-t, 3), flush=True)
    cost = time.process_time()-t
    vectors = np.stack(vectors)
    if not np.allclose(np.linalg.norm(vectors, axis=1), 1.):
        raise ValueError('invalid encoding')
    target = directory/'vectors.npy'
    np.save(target, vectors, allow_pickle=False)
    write_json(directory/'units.json', items)
    details = dict(revision=REVISION, cpu_s=cost, scan_cpu_s=elapsed, encoded=len(vectors),
                   long=sum(len(counter.encode(t).ids) > 128 for t in items),
                   item_sha256=signature(items), vectors_sha256=digest(target))
    write_json(directory/'manifest.json', dict(population=source, source=HASHES,
                                               encoding=details, prompts=meta))
    print(details, flush=True)


class Cache:
    def __init__(self, directory):
        self.meta = json.loads((directory/'manifest.json').read_text())
        items = json.loads((directory/'units.json').read_text())
        path = directory/'vectors.npy'
        details = self.meta['encoding']
        if self.meta['source'] != HASHES or details['revision'] != REVISION:
            raise ValueError('changed data or model')
        if details['item_sha256'] != signature(items) or details['vectors_sha256'] != digest(path):
            raise ValueError('cache mismatch')
        self.rows = np.load(path, allow_pickle=False)
        self.index = {s: i for i, s in enumerate(items)}

    def encode(self, row):
        return self.rows[[self.index[s] for s in row]]

    def candidates(self, pair):
        return np.stack([self.encode(x.clean) for x in pair], axis=1)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('root', 'model', 'directory'):
        p.add_argument(name, type=Path)
    run(**vars(p.parse_args()))
