"""Matched physical content under aligned replacement and independent insertion."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from research.assignment.design import rng, lang_id

N, Q = 12, 3
EDITS = ('base', 'delete', 'add', 'replace', 'independent', 'excerpt')


@dataclass(frozen=True)
class Plan:
    keep: np.ndarray
    positions_12: np.ndarray
    positions_15: np.ndarray
    donor_order: np.ndarray
    starts: np.ndarray

    def __getitem__(self, selection):
        return Plan(*[getattr(self, name)[selection] for name in self.__dataclass_fields__])

    def apply(self, orders, edit):
        a = np.asarray(orders)
        b = len(self.keep)
        if a.shape != (b, N) or a.dtype.kind not in 'iu':
            raise ValueError('bad orders')
        if not (np.sort(a, axis=1) == np.arange(N)).all():
            raise ValueError('not a permutation')
        if edit == 'base':
            return a.copy()
        live = np.take_along_axis(self.keep, a, axis=1)
        if edit == 'excerpt':
            return np.take_along_axis(a, self.starts[:,None]+np.arange(N-Q), axis=1)
        if edit == 'delete':
            return a[live].reshape(b, N-Q)
        if edit == 'replace':
            donor = (~self.keep).cumsum(axis=1)-1+N
            return np.where(live, a, np.take_along_axis(donor, a, axis=1))
        if edit == 'independent':
            positions, src = self.positions_12, a[live]
        elif edit == 'add':
            positions, src = self.positions_15, a
        else:
            raise ValueError('unknown edit')
        out = np.empty(positions.shape, dtype=int)
        out[positions] = self.donor_order.ravel() + N
        out[~positions] = src.ravel()
        return out


def plan(lang, count, partition):
    if count < 1:
        raise ValueError('positive count required')
    random = rng(44171, lang_id(lang), partition)

    def shuffle(n):
        return random.permuted(np.broadcast_to(np.arange(n), (count, n)), axis=1)

    return Plan(shuffle(N) >= Q, shuffle(N) < Q, shuffle(N+Q) < Q,
                shuffle(Q), random.integers(0, Q+1, size=count))


def divide(vectors):
    """Split one half into 12-item sources and 3-item donor pools."""
    if len(vectors) % (N+Q) or vectors.ndim != 3 or vectors.shape[1] != 2:
        raise ValueError('expected (15*groups, 2, dim)')
    total = len(vectors) // (N+Q)
    src, donors = np.split(vectors, [total*N])
    return np.concatenate([src.reshape(total, N, 2, -1), donors.reshape(total, Q, 2, -1)], axis=1)
