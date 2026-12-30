"""S84-B. Blind integer reading from an extractive summary, with no presence test.

All calls use a matrix of sentence embeddings in text order. The sender may
omit sentences. The reader needs only the retained vectors, bit width and seed.
The sender should always verify by calling decode on the proposed summary.
"""
from __future__ import annotations

import operator

import numpy as np


def _integer(x, name):
    if isinstance(x, (bool, np.bool_)):
        raise ValueError(f"{name} must be an integer")
    try:
        return operator.index(x)
    except TypeError as e:
        raise ValueError(f"{name} must be an integer") from e


def _setup(vectors, bits, seed):
    bits = _integer(bits, "bits")
    seed = _integer(seed, "seed")
    if not 1 <= bits <= 12 or seed < 0:
        raise ValueError("use 1 to 12 bits and a nonnegative seed")
    x = np.asarray(vectors, dtype=np.float64)
    if x.ndim != 2 or len(x) < 2 or x.shape[1] == 0 or not np.isfinite(x).all():
        raise ValueError("need a matrix of at least two finite sentence vectors")
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    if np.any(norms == 0) or not np.isfinite(norms).all():
        raise ValueError("invalid sentence norm")
    sizes = [1 << (min(bits - offset, 4) - 1) for offset in range(0, bits, 4)]
    return x / norms, sizes, seed


def _directions(k, d, sizes, seed):
    g = np.random.default_rng([84, 2, seed]).standard_normal((k, sum(sizes), d))
    return (g - g.mean(axis=0)) / np.sqrt(k - 1)


def decode(vectors_selected, bits, seed=2039) -> int:
    """Forced reading. Unmarked text also returns a number."""
    x, sizes, seed = _setup(vectors_selected, bits, seed)
    g = _directions(len(x), x.shape[1], sizes, seed)
    scores = np.einsum("icd,id->c", g, x - x[0])
    result = offset = 0
    for i, size in enumerate(sizes):
        s = scores[offset:offset+size]
        j = int(np.argmax(np.abs(s)))
        result |= (2*j + int(s[j] < 0)) << (4*i)
        offset += size
    return result


def _margins(scores, sizes, value):
    """Minimum and mean advantage over a competing symbol, per path."""
    offset = 0
    margins = []
    for size in sizes:
        s = scores[:, offset:offset+size]
        target = (value >> 1) % size
        signed = s[:, target] * (1 - 2*(value & 1))
        other = np.abs(s)
        other[:, target] = -signed
        margins.append(signed - other.max(axis=1))
        offset += size
        value >>= 4
    m = np.stack(margins)
    return m.min(axis=0), m.mean(axis=0)


def _utility(x, k, importance):
    if importance is None:
        a = x @ x.mean(axis=0)
    else:
        a = np.asarray(importance, dtype=float)
        if a.shape != (len(x),) or not np.isfinite(a).all():
            raise ValueError("need a finite importance value per sentence")
    # Prefer central sentences and retain the opening if feasible.
    utility = .25 * (a - a.min()) / max(np.ptp(a), 1e-12) / np.sqrt(k)
    utility[0] += .2
    return utility


def encode(vectors, value, bits, k, seed=2039, importance=None) -> tuple[int, ...]:
    """Return k increasing zero-based indices, even if the payload did not fit.

    At each prefix keep at most 64 candidate paths per length. Optional
    importance scores reward larger values. The default uses centrality.
    """
    x, sizes, seed = _setup(vectors, bits, seed)
    k = _integer(k, "k")
    value = _integer(value, "value")
    if not 2 <= k <= len(x) or not 0 <= value < (1 << int(bits)):
        raise ValueError("need 2 <= k <= sentence count and value fitting in bits")
    utility = _utility(x, k, importance)
    skipped = len(x) - k
    if not skipped:
        return tuple(range(k))
    g = _directions(k, x.shape[1], sizes, seed)
    # Centering the source matrix only shifts all complete scores by zero.
    x = x - x.mean(axis=0)
    # At (i,j) paths used i sentences and skipped j. The last step was
    # either keeping source i+j-1 or dropping it. No reordering is possible.
    empty = (np.zeros((1, sum(sizes))), np.zeros(1), np.empty((1, 0), dtype=int))
    states = [empty] * (skipped+1)
    for i in range(1, k+1):
        contribution = x[i-1:i+skipped] @ g[i-1].T
        for j in range(skipped+1):
            scores, weight, path = states[j]
            scores = scores + contribution[j]
            weight = weight + utility[i+j-1]
            path = np.column_stack((path, np.full(len(path), i+j-1)))
            if j:
                alt, bonus, prev = states[j-1]
                scores = np.concatenate((scores, alt))
                weight = np.concatenate((weight, bonus))
                path = np.concatenate((path, prev))
            final = i == k and j == skipped
            if len(scores) > 64 or final:
                worst, avg = _margins(scores, sizes, value)
                rank = worst + .16 * avg + weight
                if final:
                    if (worst > 1e-12).any():
                        rank[worst <= 1e-12] = -np.inf
                    return tuple(map(int, path[np.argmax(rank)]))
                top = np.argsort(-rank, kind="stable")[:64]
                scores, weight, path = scores[top], weight[top], path[top]
            states[j] = scores, weight, path
    raise AssertionError("no summary")
