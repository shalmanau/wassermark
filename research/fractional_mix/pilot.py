"""H8m. Design and test with Gaussian tables only. No inputs from user texts."""

from __future__ import annotations

import argparse
from itertools import combinations, permutations
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.special import ndtr, ndtri

from wassermark.fractional import place_rows, position_map, read_rows
from wassermark.linear import slot_probabilities

K = 6
SIZES = tuple(range(8, 17))
SEEDS = (872001, 872002, 872003)
PRIMARY = (12, 9)
LENGTHS = (PRIMARY, (8, 6), (12, 12), (12, 10), (16, 12), (12, 6))
TRANSFERS = (0.65, 0.45, 0.8, 1.0)
ALPHAS = (0.01, 0.001)
METHODS = ("linear6", "step6", "read", "joint", "known")
TRAIN = 2048
ROUNDS = 5


def center(table):
    return table - table.mean(axis=0)


def unit(table):
    c = center(table)
    norm = np.linalg.norm(c)
    if not np.isfinite(norm) or norm < 1e-12:
        raise ValueError("unidentifiable direction")
    w = c / norm
    if np.max(np.abs(w.mean(axis=0))) > 1e-10 or abs(1 - np.linalg.norm(w)) > 1e-10:
        raise ArithmeticError("non-centered or non-normalized weight")
    return w


def law():
    output = {}
    for n in SIZES:
        observed = range((3 * n + 3) // 4, n + 1)
        for m in observed:
            output[n, m] = 1.0 / (len(SIZES) * len(observed))
    if abs(sum(output.values()) - 1) > 1e-12:
        raise ArithmeticError("invalid length law")
    return output


def order_tables(tables, slots):
    """Apply one assignment per table. Resolve identical slot ties by ID."""
    n = len(slots)
    if tables.ndim != 3 or tables.shape[1:] != slots.shape:
        raise ValueError("expected a batch with the same shape as the slots")
    batch = len(tables)
    scores = tables @ slots.T
    orders = np.empty((batch, n), dtype=np.int64)
    for i, matrix in enumerate(scores):
        rows, cols = linear_sum_assignment(matrix, maximize=True)
        orders[i, cols] = rows
    _, groups = np.unique(slots, axis=0, return_inverse=True)
    for g in np.unique(groups):
        block = np.flatnonzero(groups == g)
        if block.size > 1:
            orders[:, block] = np.sort(orders[:, block], axis=1)
    return tables[np.arange(batch)[:, None], orders]


def train_means(samples, slots):
    return {n: order_tables(x, slots[n]).mean(axis=0) for n, x in samples.items()}


def update_receivers(d, prior):
    updated = {}
    for (n, m), p in prior.items():
        updated[m] = updated.get(m, 0.0) + p * (slot_probabilities(m, n) @ d[n])
    return {m: unit(b) for m, b in updated.items()}


def update_senders(weights, prior):
    updated = {}
    for (n, m), p in prior.items():
        updated[n] = updated.get(n, 0.0) + p * (slot_probabilities(m, n).T @ weights[m])
    return updated


def objective(d, weights, prior):
    return float(sum(
        p * np.sum(weights[m] * (slot_probabilities(m, n) @ d[n]))
        for (n, m), p in prior.items()
    ))


def fit():
    start = perf_counter()
    prior = law()
    samples = {
        n: np.random.default_rng([872000, n]).standard_normal((TRAIN, n, K)) for n in SIZES
    }
    source = {n: position_map(n, K) for n in SIZES}
    naive = {m: unit(position_map(m, K)) for m in sorted({m for n, m in prior})}
    initial = train_means(samples, source)
    read = update_receivers(initial, prior)
    steps = [objective(initial, naive, prior), objective(initial, read, prior)]
    current = read
    for _ in range(ROUNDS):
        optimized = update_senders(current, prior)
        means = train_means(samples, optimized)
        steps.append(objective(means, current, prior))
        current = update_receivers(means, prior)
        steps.append(objective(means, current, prior))
    if np.min(np.diff(steps)) < -1e-10:
        raise ArithmeticError("a sender or receiver update decreased the objective")
    print("training objective", np.round(steps, 5), flush=True)
    return {
        "train_samples_per_n": TRAIN,
        "rounds": ROUNDS,
        "seed_prefix": 872000,
        "objective_linear_read_then_sender_receiver": steps,
        "wall_seconds": perf_counter() - start,
        "initial_means": initial,
        "read": read,
        "joint_send": optimized,
        "joint_receive": current,
    }


def designs(n, m, trained):
    w = {
        "linear6": unit(position_map(m, K)),
        "step6": unit(position_map(m, K, "step")),
        "read": trained["read"][m],
        "joint": trained["joint_receive"][m],
        "known": unit(slot_probabilities(m, n) @ trained["initial_means"][n]),
    }
    a = {
        "linear6": position_map(n, K),
        "step6": position_map(n, K, "step"),
        "joint": trained["joint_send"][n],
    }
    return a, w


def verify_small():
    rng = np.random.default_rng(872200)
    checks = {"assignment": [], "reduction": [], "implemented_control": [], "zero_signal": []}
    for n in range(2, 7):
        x = rng.standard_normal((n, K))
        for m in range(2, n + 1):
            subsets = np.array(list(combinations(range(n), m)))
            w = unit(rng.standard_normal((m, K)))
            nominal = slot_probabilities(m, n).T @ w
            perm = np.array(list(permutations(range(n))))
            direct = np.sum(x[perm][:, subsets] * w, axis=(2, 3)).mean(axis=1)
            reduced = np.sum(x[perm] * nominal, axis=(1, 2))
            chosen = order_tables(x[None], nominal)[0]
            actual = np.sum(chosen * nominal)
            checks["assignment"].append(float(abs(actual - direct.max())))
            checks["reduction"].append(float(np.abs(reduced - direct).max()))
    for n, m in LENGTHS:
        tables = rng.standard_normal((12, n, K))
        for shape in ("linear", "step"):
            slots = position_map(n, K, shape)
            weight = unit(position_map(m, K, shape))
            for x, out in zip(tables, order_tables(tables, slots), strict=True):
                # Effective projection table x equals U G^T for U=I_n, G=x^T.
                # Reading raw x with G=I_K instead would use the R denominator.
                perm = place_rows(np.eye(n), x.T, shape=shape)
                np.testing.assert_array_equal(x[perm], out)
                z = read_rows(np.eye(m), out[:m].T, shape=shape)
                checks["implemented_control"].append(float(abs(z - (weight * out[:m]).sum())))
    for a in ALPHAS:
        value = rejection(rng.standard_normal(4096), 0.0, a)
        checks["zero_signal"].append(float(np.max(abs(value - a))))
    record = {k: {"n": len(v), "max_error": max(v)} for k, v in checks.items()}
    for key, row in record.items():
        if row["max_error"] > (1e-12 if key == "zero_signal" else 1e-9):
            raise ArithmeticError(f"inconsistent {key}")
    return record


def rejection(signal, rho, alpha):
    q = -ndtri(alpha)
    if rho == 1.0:
        return (signal > q).astype(float)
    return ndtr((rho * signal - q) / np.sqrt(1 - rho ** 2))


def measurement(values):
    mean = float(np.mean(values))
    se = float(np.std(values, ddof=1) / np.sqrt(len(values)))
    return {"mean": mean, "se": se, "lo": mean - 1.96 * se, "hi": mean + 1.96 * se}


def verify_step(signal, maximum, n, m):
    if n % K != 0:
        raise ValueError("the closed step formula requires equal group sizes")
    g = position_map(n, K, "step")
    h = position_map(m, K, "step")
    mismatch = 1.0 - h @ g.T
    count = float((slot_probabilities(m, n) * mismatch).sum())
    multiplier = m * (1 - K * count / ((K - 1) * m)) / np.linalg.norm(center(h))
    prediction = multiplier * maximum / n
    diff = measurement(signal - prediction)
    if abs(diff["mean"]) > 5 * diff["se"] + 1e-12:
        raise ArithmeticError("step mean disagrees with the finite-length formula")
    return {
        "expected_mismatches": count,
        "multiplier_of_score_per_row": multiplier,
        "mean_prediction": float(prediction.mean()),
        "mean_observed": float(signal.mean()),
        "paired_error": diff,
    }


def draw(n, m, seed, a, w):
    rng = np.random.default_rng([seed, n, m])
    size = 8192 if (n, m) == PRIMARY else 2048
    raw = rng.standard_normal((size, n, K))
    mask = np.sort(rng.random((size, n)).argsort(axis=1)[:, :m], axis=1)
    rows = np.arange(size)[:, None]
    signals = {}
    for kind, slots in a.items():
        assigned = order_tables(raw, slots)
        received = assigned[rows, mask]
        if kind == "step6":
            maximum = (assigned * slots).sum(axis=(1, 2))
        used = ("linear6", "read", "known") if kind == "linear6" else (kind,)
        for label in used:
            signals[label] = (received * w[label]).sum(axis=(1, 2))
    return signals, maximum


def compare(n, m, trained):
    a, w = designs(n, m, trained)
    rows = [draw(n, m, seed, a, w) for seed in SEEDS]
    signals = {k: np.concatenate([r[0][k] for r in rows]) for k in METHODS}
    output = {
        "n": n, "m": m,
        "draws": int(len(signals["joint"])),
        "signal": {k: measurement(s) for k, s in signals.items()},
        "rates": [],
    }
    if (n, m) == PRIMARY:
        maximum = np.concatenate([r[1] for r in rows])
        output["step_check"] = verify_step(signals["step6"], maximum, n, m)
    for rho in TRANSFERS:
        for alpha in ALPHAS:
            vals = {k: rejection(s, rho, alpha) for k, s in signals.items()}
            rates = {
                k: {
                    "power": measurement(scores),
                    "minus_linear6": measurement(scores - vals["linear6"]),
                    "by_seed": {str(seed): float(part.mean()) for seed, part in zip(
                        SEEDS, np.split(scores, len(SEEDS)), strict=True
                    )},
                }
                for k, scores in vals.items()
            }
            output["rates"].append({"rho": rho, "alpha": alpha, "methods": rates})
    print(n, m, {k: round(v["power"]["mean"], 5)
                 for k, v in output["rates"][0]["methods"].items()}, flush=True)
    return output


def as_json_array(x):
    if isinstance(x, np.ndarray):
        return x.tolist()
    raise TypeError(type(x).__name__)


def main(path):
    checks = verify_small()
    trained = fit()
    outcomes = [compare(n, m, trained) for n, m in LENGTHS]
    contrasts = {
        (row["n"], row["m"]): row["rates"][0]["methods"]["joint"]["minus_linear6"]
        for row in outcomes
    }
    primary = contrasts[PRIMARY]
    clean = contrasts[PRIMARY[0], PRIMARY[0]]
    result = {
        "checks": checks,
        "training": {k: v for k, v in trained.items() if k != "initial_means"},
        "results": outcomes,
        "primary_gain": primary,
        "no_deletion_gain": clean,
        "eligible": primary["mean"] >= 0.05 and primary["lo"] > 0 and clean["mean"] >= -0.03,
    }
    path.write_text(json.dumps(result, indent=2, allow_nan=False, default=as_json_array) + "\n")
    print("eligible", result["eligible"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    main(args.output)
