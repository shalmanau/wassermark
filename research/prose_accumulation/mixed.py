"""Unconditional sentence-choice pilot with simulated transfer of stored spans."""
from __future__ import annotations

import numpy as np
from scipy.special import ndtr

from research.contrast.batch_controls import _greedy, baseline_choices

from .corpus import blend, spans
from .fields import CORE, COUNTER, cosine, scalar_reader, select
from .prepare import VIEWS


def plans(x, d, g, coins):
    """The sender sees only clean, aligned options in their original order."""
    keys = g[:, :len(d)]
    spectral = select(d, keys, coins, True)
    absolute = select(d, keys, coins, False)
    first = keys[:, 0]@x[0].T
    start = first[np.arange(len(g)), np.abs(first).argmax(axis=1)]
    locked = np.where(start < 0., -1., 1.)
    return {
        'C3S': spectral, 'C3F': spectral, 'C3U': spectral,
        'Raw': absolute, 'Center': absolute,
        'SemField': baseline_choices(x, keys, 'semfield'),
        'SemField-PL': _greedy(x, locked[:, None]*keys[:, 0], 0)[0],
        'TraitMark': baseline_choices(x, keys, 'trait_pos'),
    }


def transform(n, name):
    """Coefficient matrix for n observed units. No reference to the source m."""
    if name == 'Raw':
        return np.eye(n)
    if name == 'Center':
        return np.eye(n)-1./n
    if name not in CORE:
        raise KeyError(name)
    a = cosine(n).T.copy()
    if name != 'C3U':
        a[0] = 0.
    if name == 'C3S':
        a *= np.sinc(np.arange(n)/n)[:, None]
    return a


def gather(matrix, table, lengths, rows, name):
    """Detector on padded lists of row indices. No unselected row contributes."""
    values = np.ones(len(table))
    raw = table@matrix.T
    gram = matrix@matrix.T
    for n in np.unique(lengths):
        if not n:
            continue
        take = np.flatnonzero(lengths == n)
        ids = rows[take, :n]
        if name == 'TraitMark':
            dots = raw[take[:, None], np.arange(n)[None], ids]
            norms = np.linalg.norm(table[take, :n], axis=2)
            v = np.diag(gram)[ids].sum(axis=1)/matrix.shape[1]
            z = (dots/norms).sum(axis=1)/np.sqrt(v)
            values[take] = 2.*ndtr(-np.abs(z))
            continue
        dots = gram[ids[:, :, None], ids[:, None, :]]
        if name in ('SemField', 'SemField-PL'):
            numer = raw[take[:, None], 0, ids].sum(axis=1)
            norm2 = dots.sum(axis=(1, 2))
        else:
            a = transform(n, name)
            scores = raw[take[:, None, None], np.arange(n)[None, :, None], ids[:, None, :]]
            numer = np.einsum('bij,ij->b', scores, a)
            norm2 = np.einsum('bij,ij->b', dots, a.T@a)
        good = norm2 > 1.e-12
        z = numer[good]/np.sqrt(norm2[good])
        values[take[good]] = 2.*ndtr(-np.abs(z)) if name == 'SemField-PL' else ndtr(-z)
        # Re-evaluate near a singular sum to avoid cancellation through its Gram matrix.
        for j in np.flatnonzero(~good):
            ix = take[j]
            values[ix] = scalar_reader(matrix[ids[j]], table[ix], name)
    return values


def encode_paths(mapping, index, choices):
    """After an exhaustive parser check a span concatenation equals the visible parse."""
    m = len(mapping)
    paths = [tuple(index[text] for i, j in enumerate(row) for text in mapping[i][j])
             for row in choices]
    if choices.shape[1] != m:
        raise ValueError('incompatible path length')
    n = np.asarray([len(x) for x in paths], dtype=int)
    rows = np.zeros((len(paths), n.max()), dtype=int)
    for i, row in enumerate(paths):
        rows[i, :len(row)] = row
    return n, rows


def simulate(cache, pair, g, chosen, ordinary):
    names = (*CORE, *COUNTER)
    marked, null = [np.empty((len(names), len(VIEWS), len(g))) for _ in range(2)]
    error = 0.
    for j, view in enumerate(VIEWS):
        mapping = spans(pair, view)
        words = sorted({s for row in mapping for pos in row for s in pos})
        index = {x: i for i, x in enumerate(words)}
        vectors = cache.encode(words)
        groups = {}
        for a, output in ((chosen, marked), (None, null)):
            for k, name in enumerate(names):
                path = ordinary if a is None else a[name]
                if id(path) not in groups:
                    groups[id(path)] = encode_paths(mapping, index, path)
                lengths, rows = groups[id(path)]
                output[k, j] = gather(vectors, g, lengths, rows, name)
                for q in (0, 1):
                    parsed = blend(mapping, path[q])
                    check = scalar_reader(cache.encode(parsed), g[q], name)
                    error = max(error, abs(check-output[k, j, q]))
    if error > 1.e-9:
        raise ArithmeticError('blind and batched mixed p-values disagree')
    return marked, null, error
