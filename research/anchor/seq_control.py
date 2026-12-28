"""Vectorized fixed-pool adaptation of SeqMark's source and mean controls.

The primary random hyperplane and acceptance mask formulas were checked
against nle18/seqmark 3c1ae8f on synthetic data. See verify_seq.py.
"""
from __future__ import annotations

import numpy as np
import torch

DIM, COUNT, TRIALS = 3, 8, 1999


def planes_and_table(seeds, d):
    generator = torch.Generator(device="cpu")
    planes = np.empty((len(seeds), DIM, d))
    masks = np.zeros((len(seeds), COUNT, COUNT), dtype=bool)
    for i, seed in enumerate(seeds):
        planes[i] = np.random.RandomState(int(seed)).randn(DIM, d)
        for word in range(COUNT):
            generator.manual_seed(int(seed) * word)
            accepted = torch.randperm(COUNT, generator=generator, device="cpu")[:2].numpy()
            masks[i, word, accepted] = True
    return planes, masks


def binary_codes(data, planes):
    x = np.asarray(data, dtype=np.float64)
    projected = planes.reshape(-1, x.shape[-1]) @ x.reshape(-1, x.shape[-1]).T
    bits = projected.reshape(len(planes), DIM, -1) > 0
    code = np.einsum("ndq,d->nq", bits, [4, 2, 1])
    return code.reshape((len(planes), *x.shape[:-1]))


def eligible(source, x, center, params):
    planes, masks = params
    starts = binary_codes(source, planes)
    ends = binary_codes(x - center[:, None, :], planes)
    return masks[np.arange(len(planes))[:, None, None], starts[:, :, None], ends]


def choose(accepted):
    """First admissible English candidate, or the last if none is admissible."""
    return np.where(accepted.any(axis=2), accepted.argmax(axis=2), accepted.shape[2]-1)


def empirical(eligible, chosen):
    """Rescore each observed document under independent control keys."""
    live, refs = eligible[:-TRIALS], eligible[-TRIALS:]
    selected = np.broadcast_to(chosen, live.shape[:2])
    hits = np.take_along_axis(live, selected[:, :, None], axis=2).sum(axis=(1, 2))
    simulated = np.zeros((TRIALS, len(live)), dtype=np.int16)
    for i, pick in enumerate(selected.T):
        simulated += refs[:, i, pick]
    p = (1 + (simulated >= hits).sum(axis=0)) / (1 + TRIALS)
    return p


def simulate(source, x, y, ref, number, fixed, draws):
    a = np.random.default_rng([68102, number]).integers(2**32, size=draws)
    b = np.random.default_rng([68103, number]).integers(2**32, size=TRIALS)
    seeds = [*fixed, *a, *b]
    if len(set(seeds)) != len(seeds):
        raise ArithmeticError("unexpected duplicate SeqMark control key")
    params = planes_and_table(seeds, x.shape[-1])
    result = {}
    for name, center in (("seq_source", source), ("seq_mean", x.mean(axis=1))):
        en = eligible(source, x, center, params)
        de = eligible(source, y, center, params)
        choice = choose(en[:-TRIALS])
        result[name] = (
            choice, {lang: (empirical(field, ref), empirical(field, choice))
                     for lang, field in (("en", en), ("de", de))}
        )
    return result
