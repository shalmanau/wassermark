"""One bit on two independent candidate lists, with exact conditional laws.

This experiment assumes the boundary between the two displayed texts is known.
A direction is a public test parameter, not a secrecy mechanism.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
from scipy.special import erf

from research.choice_payload.theory import balanced

SIGNS = balanced().astype(float)
RHO = .8
READ = dict(proposed='bilinear', xor='xor', sign='bilinear', raw='bilinear',
            free='bilinear', free_sum='linear', free_first='first', max_joint='bilinear',
            max_sum='linear', max_shared='shared', uniform='bilinear')


@dataclass(frozen=True)
class Direction:
    matrix: np.ndarray
    g: np.ndarray
    h: np.ndarray

    @classmethod
    def from_seed(cls, seed, dim=384):
        rng = np.random.Generator(np.random.PCG64(seed))
        return cls(rng.standard_normal((dim, dim)), rng.standard_normal(dim),
                   rng.standard_normal(dim))


def sign(x):
    return np.where(x < 0., -1., 1.)


def gaussian(x, rho):
    return erf(x*(rho/math.sqrt(2*(1-rho*rho))))


def planes(vectors, direction):
    """Output complete pairwise score tables for one or more pairs of lists."""
    if vectors.ndim != 4 or vectors.shape[1] != 2 or vectors.shape[2] not in (1, 4):
        raise ValueError('Expected pairs of individual embeddings or pairs of lists')
    x, y = vectors[:, 0], vectors[:, 1]
    d = vectors.shape[-1]
    bilinear = (x.reshape(-1, d) @ direction.matrix).reshape(x.shape) @ y.swapaxes(1, 2)
    u = (x @ direction.g)[..., None]
    v = (y @ direction.h)[:, None, :]
    w = (y @ direction.g)[:, None, :]
    return dict(bilinear=bilinear, xor=sign(u)*sign(v), linear=(u+v)/math.sqrt(2),
                shared=(u+w)/math.sqrt(2), first=np.broadcast_to(u, bilinear.shape),
                expected_product=gaussian(u, RHO)*gaussian(v, RHO))


def joint_valid(valid):
    return valid[:, 0, :, None] & valid[:, 1, None, :]


def split(q, constrained):
    """The axis of length 2 gives the conditional law for bit 0, then bit 1."""
    flat = q.reshape(-1, 16)
    if constrained:
        gain = flat @ SIGNS.reshape(-1, 16).T
        h = SIGNS[gain.argmax(axis=1)]
    else:
        take = np.argsort(-flat, axis=1, kind='stable')[:, :8]
        h = -np.ones_like(flat)
        np.put_along_axis(h, take, 1., axis=1)
        h = h.reshape(-1, 4, 4)
    return np.stack((1-h, 1+h), axis=1) / 16.


def extreme(s, valid):
    available = joint_valid(valid)
    fallback = joint_valid(valid | ~valid.any(axis=-1, keepdims=True))
    utility = np.stack((-s, s), axis=1)
    utility = np.where(available[:, None], utility, -np.inf)
    winners = utility == utility.max(axis=(-2, -1), keepdims=True)
    mask = available.any(axis=(-2, -1))
    winners[~mask] = fallback[~mask, None]
    return winners / winners.sum(axis=(-2, -1), keepdims=True)


def laws(original, valid):
    ok = joint_valid(valid)
    s = original['bilinear']
    soft = gaussian(s, RHO**2)*ok
    result = {
        'proposed':split(soft, True),
        'xor':split(original['expected_product']*ok, True),
        'sign':split(sign(s)*ok, True),
        'raw':split(s*ok, True),
        'free':split(soft, False),
        'free_sum':split(gaussian(original['linear'], RHO)*ok, False),
        'free_first':split(gaussian(original['first'], RHO)*valid[:, 0, :, None], False),
        'max_joint':extreme(s, valid),
        'max_sum':extreme(original['linear'], valid),
        'max_shared':extreme(original['shared'], valid),
        'uniform':np.full((len(s), 2, 4, 4), 1./16),
    }
    for method, p in result.items():
        if not np.allclose(p.sum(axis=(-2, -1)), 1.) or p.min() < 0:
            raise ValueError('Non-probability encoder')
        if not method.startswith('max_') and not np.all(p.mean(1) == 1./16):
            raise ValueError('Joint distribution is not preserved')
        if method in ('proposed', 'xor', 'sign', 'raw'):
            if not (np.all(p.sum(-1) == .25) and np.all(p.sum(-2) == .25)):
                raise ValueError('Fixed-bit marginals changed')
    return result


def choose(vectors, valid, bit, direction, rng):
    """Return one pair of indices. The caller supplies independent private sampling coins."""
    if bit not in (0, 1) or vectors.shape[:2] != (2, 4) or valid.shape != (2, 4):
        raise ValueError('One bit and two lists of four required')
    tables = planes(vectors[None], direction)
    p = laws(tables, valid[None])['proposed'][0, bit]
    return divmod(int(rng.choice(16, p=p.ravel())), 4)


def read(vectors, valid, direction):
    """Only two observed vectors are passed here. A missing visible text is an erasure."""
    if vectors.ndim != 2 or len(vectors) != 2 or len(valid) != 2:
        raise ValueError('Two observed vectors required')
    if not all(valid):
        return None
    return int(planes(vectors[None, :, None, :], direction)['bilinear'][0, 0, 0] >= 0.)


def integrate(p, scores, source_valid, observed_valid):
    """Integrate over independent fair bits and the encoder's selection randomness."""
    plus = scores >= 0
    hit = .5*np.where(plus, p[:, 1], p[:, 0])
    joint = p.mean(1)
    source_ok = joint_valid(source_valid)
    observed_ok = joint_valid(observed_valid)
    total = lambda x:x.sum(axis=(-2, -1))
    return dict(success=total(hit*source_ok*observed_ok),
                erased=total(joint*~observed_ok),
                source_loss=total(hit*~source_ok*observed_ok),
                visible_error=total((joint-hit)*observed_ok))


def quality(p, features):
    """Expected per-answer features and index total variation, not content divergence."""
    m = np.stack((p.sum(-1), p.sum(-2)), axis=2)
    result = {}
    for name, a in features.items():
        values = (m*a[:, None]).sum(-1).mean(axis=(0, 2))
        result[name] = np.array([values.mean(), *values])
    result.update(tv_pair_fixed=.5*np.abs(p-1./16).sum(axis=(-2, -1)).mean(),
                  tv_pair_fair=.5*np.abs(p.mean(1)-1./16).sum(axis=(-2, -1)).mean(),
                  tv_one_fixed=.5*np.abs(m-.25).sum(-1).mean(),
                  tv_one_fair=.5*np.abs(m.mean(1)-.25).sum(-1).mean())
    return result
