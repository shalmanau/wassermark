"""One-shot success LP and explicit balanced tables for sparse canonical edits.

The key is a fresh random row plus an independent random permutation of its
columns. A negative entry is an inactive address, not a decodable example.
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from itertools import combinations
import math
from typing import Hashable, Sequence

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import csr_matrix


def constraints(sets: Sequence[frozenset[Hashable]]) -> csr_matrix:
    """One support row per distinct observation. Deduplicate identical supports."""
    supports = {}
    for x, row in enumerate(sets):
        if not row:
            raise ValueError("empty edit set")
        for y in row:
            supports.setdefault(y, []).append(x)
    rows = sorted({tuple(ids) for ids in supports.values()})
    lengths = [len(row) for row in rows]
    indices = np.fromiter((i for row in rows for i in row), dtype=np.int32)
    return csr_matrix((np.ones(indices.size), indices, np.cumsum([0]+lengths)),
                      shape=(len(rows), len(sets)))


def _law(pi, matrix, m: int, alpha: float):
    x = np.asarray(pi, dtype=float)
    if type(m) is not int or m < 1 or not 0 <= alpha <= 1:
        raise ValueError("number of messages or alpha")
    if x.shape != (matrix.shape[1],) or np.any(x < 0) or not abs(float(x.sum())-1) < 1e-12:
        raise ValueError("probabilities must sum to 1")
    if matrix.shape[0] == 0 or np.min(matrix.sum(axis=0)) < 1:
        raise ValueError("every example needs an observation")
    return x


def synchronous_exact(pi, m: int, alpha: float) -> float:
    p = sorted(map(float, pi), reverse=True)
    tails = np.cumsum(p[::-1])[::-1]
    clipped = math.fsum(min(z, alpha/m) for z in p)
    if len(p) < m:
        return 0.
    return min(clipped, min(m*tails[j]/(m-j) for j in range(m)))


@dataclass(frozen=True)
class Solution:
    t: np.ndarray
    lower: float
    upper: float
    risk: float


def _solve(*args, **kwargs):
    result = linprog(*args, **kwargs, method="highs", options={
        "dual_feasibility_tolerance": 1e-10,
        "primal_feasibility_tolerance": 1e-10,
        "ipm_optimality_tolerance": 1e-11,
    })
    if not result.success:
        raise ArithmeticError(result.message)
    return result


def solve(pi, matrix: csr_matrix, m: int, alpha: float) -> Solution:
    """Maximize sum(t)/m, where t=m*z is the vector of inclusion probabilities."""
    x = _law(pi, matrix, m, alpha)
    upper = np.minimum(x*m, alpha)  # implied by each incident observation
    multiple = matrix[np.diff(matrix.indptr)>1, :]
    if multiple.shape[0] == 0 or np.max(multiple @ upper) <= alpha:
        t = upper
        dual = float(t.sum()/m)
    else:
        opt = _solve(-np.ones(len(x)), A_ub=multiple,
                     b_ub=np.full(multiple.shape[0], alpha),
                     bounds=np.column_stack([np.zeros(len(x)), upper]))
        t = np.clip(opt.x, 0., upper)
        over = float(np.max(multiple @ t))
        if over > alpha:
            t *= alpha/over
        # A nonnegative covering certificate, including the box constraints.
        prices = np.maximum(0., -opt.ineqlin.marginals)
        box = np.maximum(0., 1.-multiple.T @ prices)
        dual = float((alpha*prices.sum()+upper @ box)/m)
    lower = float(t.sum()/m)
    risk = float(np.max(matrix @ t))
    if risk > alpha+1e-12 or not -1e-10 <= dual-lower <= 1e-8:
        raise ArithmeticError(f"unverified solution {lower} {dual}, max={risk}")
    return Solution(t.copy(), lower, dual, risk)


def enumerate_tables(pi, matrix, m: int, alpha: float, *, common=False) -> float:
    """Independent tiny-instance LP over all admissible tables including empties."""
    x = _law(pi, matrix, m, alpha)
    if len(x) > 18:
        raise ValueError("enumeration only for small graphs")
    columns = []
    for k in range(m if common else 1, min(len(x), m)+1):
        for subset in combinations(range(len(x)), k):
            column = np.zeros(len(x))
            column[list(subset)] = 1.
            if np.all(matrix @ column <= 1):
                columns.append(column)
    if not columns:
        return 0.
    table = np.stack(columns, axis=1)
    # lambda >= 0. Unused mass is the probability of a completely blank row.
    bound = np.r_[m*x, np.full(matrix.shape[0], alpha), 1.]
    a = np.vstack([table, matrix @ table, np.ones((1, len(columns)))])
    result = _solve(-table.sum(axis=0)/m, A_ub=a, b_ub=bound, bounds=(0, 1))
    return float(-result.fun)


def adjacency(matrix: csr_matrix) -> np.ndarray:
    """True conflicts, including self. The last row/column represents blank."""
    n = matrix.shape[1]
    if n > 8192:
        raise ValueError("use a sparse adjacency implementation for larger spaces")
    conflict = np.zeros((n+1, n+1), dtype=bool)
    conflict[:n,:n] = (matrix.T @ matrix).astype(bool).toarray()
    return conflict


def conflicts(board: np.ndarray, adjacent: np.ndarray):
    for i, j in combinations(range(board.shape[1]), 2):
        bad = np.flatnonzero(adjacent[board[:, i], board[:, j]])
        if len(bad):
            return bad, i, j
    return np.empty(0, dtype=np.int64), -1, -1


def repair(board: np.ndarray, adjacent: np.ndarray, rng) -> int:
    """Swap rows in place. Every operation must remove at least one conflict."""
    d, m = board.shape
    swaps = 0
    while True:
        bad, i, j = conflicts(board, adjacent)
        if not len(bad):
            return swaps
        for row in bad:
            values = board[row]
            v = values[i]
            if not adjacent[v, values[j]]:
                continue
            trial = rng.integers(0, d*m, size=12)

            def valid(target, pos):
                w = board[target, pos]
                return (not adjacent[v, board[target]].any() and
                        not any(adjacent[w, u] for slot, u in enumerate(values) if slot != i))

            for k in trial:
                dst, pos = divmod(int(k), m)
                if valid(dst, pos):
                    break
            else:
                for k in range(d*m):
                    dst, pos = divmod(k, m)
                    if valid(dst, pos):
                        break
                else:
                    raise ArithmeticError("no safe swap")
            board[row, i], board[dst, pos] = board[dst, pos], v
            swaps += 1


def construct(matrix, weights: Sequence[int], solution: Solution, m: int, alpha: Fraction,
              d: int, seed: int) -> tuple[np.ndarray, dict]:
    """Integer realization. Marginal guarantees are checked with integer arithmetic."""
    n = matrix.shape[1]
    if len(weights) != n or m*d > 10_000_000 or min(weights) < 0 or d <= 0 or m <= 0:
        raise ValueError("invalid construction or size")
    total = sum(map(int, weights))
    if total < 1:
        raise ValueError("empty reference")
    # Flooring tiny numerical residues at exact integer boundaries is conservative.
    ideal = np.floor(solution.t*d).astype(np.int64)
    cap = np.array([int(w)*d*m//total for w in weights], dtype=np.int64)
    counts = np.minimum(ideal, cap)
    if np.min(counts) < 0 or counts.sum() > m*d:
        raise ArithmeticError("infeasible integer counts")
    coverage = np.asarray(matrix @ counts, dtype=np.int64)
    max_rows = int(coverage.max())
    if max_rows * alpha.denominator > d * alpha.numerator:
        raise ArithmeticError("risk above alpha")
    adjacent = adjacency(matrix)
    max_degree_plus_one = int((adjacent[:-1,:-1] @ counts).max())
    if 2 * max_degree_plus_one > d:
        raise ArithmeticError("weight guard for local repair violated")
    values = np.repeat(np.arange(n, dtype=np.int32), counts)
    cells = np.full(d*m, -1, dtype=np.int32)
    cells[:len(values)] = values
    rng = np.random.default_rng(seed)
    rng.shuffle(cells)
    board = cells.reshape(d, m)
    swaps = repair(board, adjacent, rng)
    active = cells[cells>=0]
    after = np.bincount(active, minlength=n)
    if not np.array_equal(after, counts) or len(conflicts(board, adjacent)[0]):
        raise ArithmeticError("post-check of active slots failed")
    # For each symbol every occupied slot in a uniform row and a random
    # permutation contributes 1/(d*m). Restoring the remainder is exact.
    residual = [d*m*int(w)-int(c)*total for w,c in zip(weights, after, strict=True)]
    missing = d*m-len(active)
    if min(residual)<0 or sum(residual) != missing*total:
        raise ArithmeticError("invalid residual distribution")
    q = len(active)/(d*m)
    if not -1e-12 <= solution.lower-q <= n/(d*m)+1e-8:
        raise ArithmeticError("integer loss")
    stats = dict(rows=d, active=len(active), success=q, loss=solution.lower-q,
                 max_rows=max_rows, max_neighborhood=max_degree_plus_one, swaps=swaps,
                 occupancy=np.bincount((board>=0).sum(axis=1), minlength=m+1).tolist())
    return board, stats
