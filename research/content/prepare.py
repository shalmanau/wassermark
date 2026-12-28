"""Prepare candidate-independent visible units for C2, entirely outside git."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from tokenizers import Tokenizer

from research.prose_context.prepare import XML_SHA, digest, write_json
from wassermark.minilm import MiniLM, REVISION
from .geometry import split_text, unit
from .news import MT_SHA, load, private

VERSIONS = ('ru', 'mt', 'ref', 'back')


def sources(directory):
    data = load(directory)
    cache = json.loads((directory/'back.json').read_text())
    if cache['header']['source'] != XML_SHA or cache['header']['weights'] != MT_SHA:
        raise ValueError('wrong translation cache')
    for plan, texts, ids in data:
        texts['back'] = [cache['outputs'][s] if i in ids else '' for i, s in enumerate(texts['ref'])]
        yield plan, texts


def deletion_paths(plan, paths):
    for path in paths:
        for i in path:
            if i not in plan.fixed:
                yield tuple(j for j in path if j != i)


def variants(plan, texts):
    paths = plan.summaries()
    for channel in VERSIONS:
        items = [tuple(texts[channel][i] for i in path) for path in paths]
        yield channel, [split_text(' '.join(t)) for t in items]
        yield channel+'_id', items
    removed = [tuple(texts['ru'][i] for i in path) for path in deletion_paths(plan, paths)]
    yield 'delete', [split_text(' '.join(t)) for t in removed]


def strings(source):
    items = set()
    for plan, texts in sources(source):
        for _, docs in variants(plan, texts):
            for row in docs:
                items.update(row)
    if '' in items:
        raise ValueError('empty unit')
    return sorted(items)


def signature(items):
    return hashlib.sha256(json.dumps(items, ensure_ascii=False).encode()).hexdigest()


def encode(directory, model, out):
    items = strings(directory)
    encoder = MiniLM(model)
    counter = Tokenizer.from_file(str(model/'tokenizer.json'))
    counter.no_truncation()
    t = time.process_time()
    encoded = []
    for i, text in enumerate(items):
        encoded.append(unit(encoder.encode(text).astype(float)))
        if not (i+1) % 100:
            print(i+1, '/', len(items), round(time.process_time()-t, 3), flush=True)
    elapsed = time.process_time()-t
    vectors = np.stack(encoded)
    path = private(out)/'vectors.npy'
    np.save(path, vectors, allow_pickle=False)
    info = dict(revision=REVISION, cpu_s=elapsed, encoded=len(vectors),
                long=sum(len(counter.encode(t).ids) > 128 for t in items),
                item_sha256=signature(items), vectors_sha256=digest(path))
    write_json(out/'vectors.json', info)
    print(info, flush=True)


class Cache:
    def __init__(self, directory, path):
        items = strings(directory)
        self.info = json.loads((path/'vectors.json').read_text())
        if self.info['revision'] != REVISION or self.info['item_sha256'] != signature(items):
            raise ValueError('inputs changed')
        if self.info['vectors_sha256'] != digest(path/'vectors.npy'):
            raise ValueError('inconsistent embedding cache')
        self.rows = dict(zip(items, np.load(path/'vectors.npy', allow_pickle=False), strict=True))

    def encode(self, text):
        return self.rows[text]


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('directory', 'model', 'out'):
        p.add_argument(name, type=Path)
    encode(**vars(p.parse_args()))
