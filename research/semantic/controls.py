"""Matched-budget order baselines for semantic lists, H1b.

The upstream DenMark CPU implementation supplies SemStamp hyperplanes, masks,
hashes and the original first-accepted rule. All methods can only permute
the same items. No sentence proposal, substitution or resampling is allowed.
"""

from __future__ import annotations

import numpy as np
import torch
from denmark.baselines.semstamp import model as semstamp
from scipy.optimize import linear_sum_assignment
from semfield.semfield import field_statistic

from wassermark.semantic import inversion_pvalue, order_projection, positional_z


def assign(x, directions):
    """Maximize sum_i dot(x[perm[i]], g[i]) via linear sum assignment."""
    return linear_sum_assignment(directions[:len(x)] @ x.T, maximize=True)[1]


def assignment_score(x, directions):
    """Unit-normalized centered positional projections."""
    y = x - x.mean(axis=0)
    denom = np.linalg.norm(y)
    if denom <= 1e-12:
        return 0.0
    return float(np.sum(directions[:len(x)] * y) / denom)


def transition_table():
    table = np.zeros((8, 8), dtype=np.int8)
    for i in range(8):
        allowed = semstamp.valid_bins_from_previous_hash(i, 3, 0.25, rng_device="cpu")
        table[i, list(allowed)] = 1
    return table


def lsh(x, planes):
    """Use exactly the CPU implementation released in DenMark."""
    flat = np.asarray(x, dtype=np.float32).reshape(-1, x.shape[-1]).copy()
    codes, margins, _ = semstamp.embedding_hashes_and_margins(
        torch.from_numpy(flat), planes
    )
    return codes.numpy().reshape(x.shape[:-1]), margins.numpy().reshape(x.shape[:-1])


def first_match(cells, margins, table):
    """Reserve the initial prompt item and scan all remaining items in file order."""
    remaining = list(range(1, len(cells)))
    selected = [0]
    while remaining:
        allowed = np.flatnonzero(table[cells[selected[-1]]])
        for gap in (0.02, 0.0):
            j = semstamp.first_accepted_candidate(
                cells[remaining], margins[remaining], [True] * len(remaining), allowed, gap
            )
            if j is not None:
                break
        selected.append(remaining.pop(j if j is not None else 0))
    return selected


class BestTransitions:
    """Exact dynamic program over eight cell multiplicities, not item subsets.

    For a remaining count vector c and predecessor i, the optimal number of
    hits is V(c,i)=max_{j:c_j>0} [green(i,j)+V(c-e_j,j)]. We store V(c-e_j,j)
    for all eligible next cells j. This allows deterministic tie-breaking in
    the original order of the items. The first cell has no incoming edge.
    """

    def __init__(self, table, max_length=16):
        self.table = np.asarray(table, dtype=np.int8)
        self.steps = (max_length + 1) ** np.arange(8, dtype=np.int64)
        self.layers = [None]
        states = np.array([0], dtype=np.int64)
        values = np.zeros((1, 8), dtype=np.int8)
        for _ in range(max_length):
            prev = states
            states = np.unique(prev[:, None] + self.steps)
            reward = np.full((len(states), 8), -2, dtype=np.int8)
            for cell, step in enumerate(self.steps):
                live = states // step % (max_length + 1) != 0
                ix = np.searchsorted(prev, states[live] - step)
                reward[live, cell] = values[ix, cell]
            values = (reward[:, None, :] + self.table[None, :, :]).max(axis=2)
            self.layers.append((states, reward))

    def orders(self, codes):
        count, n = codes.shape
        remaining = self.steps[codes].sum(axis=1)
        batch = np.arange(count)
        chosen = np.zeros_like(codes, dtype=bool)
        result = np.empty_like(codes)
        for k in range(n):
            states, reward = self.layers[n - k]
            utility = reward[np.searchsorted(states, remaining)]
            if k:
                utility += self.table[last]
            by_item = np.take_along_axis(utility, codes, axis=1)
            by_item[chosen] = -9
            selected = by_item.argmax(axis=1)
            chosen[batch, selected] = True
            result[:, k] = selected
            last = codes[batch, selected]
            remaining -= self.steps[last]
        return result


def same_order(rows, perm):
    return rows[np.arange(len(perm))[:, None], perm]


def projections(x, key):
    """Store invalid whitened rows as NaNs for explicit abstention downstream."""
    raw = (x @ key).astype(float)
    white = np.full_like(raw, np.nan)
    ratios = np.zeros(len(x))
    for i, row in enumerate(x):
        scores, ratios[i] = order_projection(row, key)
        if scores is not None:
            white[i] = scores
    return raw, white, ratios


def rank_scores(values):
    """Higher score means more evidence. Abstentions use a sentinel below all D."""
    n = values.shape[1]
    i, j = np.triu_indices(n, k=1)
    counts = (values[:, i] > values[:, j]).sum(axis=1)
    invalid = ~np.isfinite(values).all(axis=1)
    scale = np.maximum(1, np.max(np.abs(values), axis=1))
    invalid |= np.min(np.diff(np.sort(values), axis=1), axis=1) <= 1e-10 * scale
    counts[invalid] = len(i) + 1
    tails = np.array([inversion_pvalue(n, k) for k in range(len(i) + 1)] + [1.0])
    return -counts, tails[counts], invalid


class Controls:
    def __init__(self, seed, dim, dp):
        self.dp = dp
        self.directions = np.random.default_rng(seed).standard_normal((16, dim))
        self.g = self.directions[0]
        self.planes = semstamp.build_lsh_hyperplanes(3, dim, seed=seed)

    def permutations(self, x):
        raw, white, _ = projections(x, self.g)
        codes, margins = lsh(x, self.planes)
        original = np.broadcast_to(np.arange(x.shape[1]), x.shape[:2])
        result = {
            "whiten": np.argsort(white, axis=1),
            "raw": np.argsort(raw, axis=1),
            "assign": np.stack([assign(r, self.directions) for r in x]),
            "first": np.array([
                first_match(c, m, self.dp.table)
                for c, m in zip(codes, margins, strict=True)
            ]),
            "optimal": self.dp.orders(codes),
        }
        for method, values in [("raw", raw), ("whiten", white)]:
            invalid = rank_scores(values)[2]
            result[method][invalid] = original[invalid]
        if not all(np.array_equal(np.sort(v, axis=1), original) for v in result.values()):
            raise AssertionError("watermark changed the set of items")
        result["trend"] = result["raw"]
        result["field"] = result["whiten"]
        return result

    def score(self, x, perms):
        """Return (scores, analytic lower-tail error probabilities, abstentions)."""
        from scipy.special import ndtr

        raw, white, ratios = projections(x, self.g)
        codes, _ = lsh(x, self.planes)
        out = {}
        for name, perm in perms.items():
            nil = np.zeros(len(x), dtype=bool)
            if name in ("whiten", "raw"):
                y = white if name == "whiten" else raw
                out[name] = rank_scores(same_order(y, perm))
            elif name in ("first", "optimal"):
                p = same_order(codes, perm)
                hits = self.dp.table[p[:, :-1], p[:, 1:]].sum(axis=1)
                out[name] = (hits, None, nil)
            else:
                def stat(row):
                    if name == "trend":
                        return positional_z(row, self.g)
                    if name == "assign":
                        return assignment_score(row, self.directions)
                    if name == "field":
                        return field_statistic(row, self.g).z_score
                    raise ValueError(name)
                scores = np.array([
                    stat(r[ix].astype(np.float64)) for r, ix in zip(x, perm, strict=True)
                ])
                out[name] = (scores, ndtr(-scores), nil)
        return out, ratios
