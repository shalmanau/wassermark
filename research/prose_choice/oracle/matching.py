"""Finite batch assignment under a fixed binary success rule."""
from __future__ import annotations

from itertools import permutations, product

import numpy as np
from scipy.optimize import linear_sum_assignment, linprog

from research.prose_choice.transfer.evaluate import read_text


def match(events, row_order):
    """Return one column for each key, maximizing the number of successes."""
    if events.ndim != 2 or events.shape[0] != events.shape[1]:
        raise ValueError("the candidate and direction batches must be square")
    labels = linear_sum_assignment(events[row_order], maximize=True)[1]
    result = np.empty_like(labels)
    result[row_order] = labels
    return result


def path_indices(observation, paths):
    m = len(observation.ids)
    flat = observation.ids[np.arange(m), paths].reshape(len(paths), -1)
    use = flat >= 0
    sizes = use.sum(axis=1)
    take = np.broadcast_to(np.arange(len(flat))[:, None], flat.shape)
    places = use.cumsum(axis=-1) - 1
    # Extra slots gather an explicit zero instead of a hidden pre-translation boundary.
    values = np.full((len(flat), sizes.max()), len(observation.matrix), dtype=int)
    values[take[use], places[use]] = flat[use]
    return values, np.sqrt(sizes)


def all_scores(v, g, table):
    """Read each full paragraph with each one of the proposed keys."""
    ids, denom = table
    active = g[:, :ids.shape[1]]
    projections = active @ np.vstack((v, np.zeros((1, v.shape[-1])))).T
    out = np.zeros((len(g), len(ids)))
    for i, labels in enumerate(ids.T):
        out += projections[:, i, labels]
    return out / denom


def check_scores(model, observation, paths, scores, seeds):
    for i in [0, -1]:
        for j in [0, 3, 5, len(paths)//2, -1]:
            selected = observation.texts[np.arange(len(paths[j])), paths[j]]
            direct = read_text(model, " ".join(selected), seeds[i], observation.lookup)
            if not np.isclose(scores[i, j], direct, rtol=1e-10, atol=1e-9):
                raise ArithmeticError("oracle matrix disagrees with joined-text detector")


def verify():
    from research.prose_choice.transfer.evaluate import Observation
    from research.prose_choice.transfer.metric import Metric, normalize
    from research.prose_choice.choice import directions

    rng = np.random.default_rng(54114)
    worst = 0.0
    for _ in range(20):
        rows, n = 7, 5
        p = rng.random(rows)
        p /= p.sum()
        events = rng.random((rows, n)) < .34
        cuts = []
        for mask in product((False, True), repeat=n):
            union = events[:, np.array(mask)].any(axis=-1)
            cuts.append(1 - sum(mask)/n + p[union].sum())
        # Direct primal transport LP including unsuccessful cells.
        constraints = np.vstack((
            np.kron(np.eye(rows), np.ones((1, n))),
            np.kron(np.ones((1, rows)), np.eye(n)),
        ))
        opt = linprog(-events.astype(float).ravel(), A_eq=constraints,
                      b_eq=np.r_[p, np.ones(n)/n], method="highs",
                      options={"threads": 1})
        if not opt.success:
            raise ArithmeticError(opt.message)
        worst = max(worst, abs(float(opt.fun) + min(cuts)))
    if worst > 1e-10:
        raise ArithmeticError("LP is inconsistent with min cut")

    values = rng.random((5, 5)) < .41
    best = max(int(values[np.arange(5), order].sum()) for order in permutations(range(5)))
    hits = np.zeros((5, 5))
    for perm in permutations(range(5)):
        for shuffle in permutations(range(5)):
            order = np.array(perm)
            outcome = match(values[order], np.array(shuffle))
            if values[order, outcome].sum() != best:
                raise ArithmeticError("incorrect matching")
            hits[np.arange(5), outcome] += 1
    if not np.all(hits == hits[0, 0]):
        raise ArithmeticError("columns are not uniform after exchangeable row sampling")

    phrases = np.array([["A.", "B. C."], ["D! E.", "F."], ["G.", "H."]])
    pieces = ["B.", "C.", "D!", "E."]
    q = normalize(rng.normal(size=(*phrases.shape, 7)))
    extra = {piece: normalize(rng.normal(size=7)) for piece in pieces}
    obs = Observation.parse(phrases, q, extra)
    paths = np.array(list(product(range(2), repeat=3)))
    table = path_indices(obs, paths)
    seeds = (54101, 54107)
    g = np.stack([directions(s, 5, 7) for s in seeds])
    check_scores(Metric("raw"), obs, paths, all_scores(obs.matrix, g, table), seeds)
    return {
        "max_min_cut_error_against_lp": worst,
        "primal_checks": 20,
        "assignments_checked": 120**2,
        "marginal_counts": hits.astype(int).tolist(),
        "joined_text": True,
    }
