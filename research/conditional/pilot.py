"""H10 pilot. Uses only the 84 previously examined Multi30K validation groups."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import process_time

import numpy as np
from scipy.special import ndtr

from research.smooth.pilot import ALPHAS, COUNT, N, SEEDS, edits
from wassermark.assignment import slot_key
from wassermark.conditional import prepare
from wassermark.evaluation import paired_delta
from wassermark.fractional import mark

LABELS = ("en", "de", "de_delete", "de_adj", "shuffle")
DRAWS = 9999
METHODS = ("analytic", "adjusted", "fitted", "mc")
MAIN = "de_delete"
DURATION = ("prepare", "full", "early_uniform", "early_marked", "exact")
HERE = Path(__file__).parent


def timing(fn, *args, **kwargs):
    start = process_time()
    out = fn(*args, **kwargs)
    return out, 1000 * (process_time() - start)


def summary(x):
    return {
        "n": len(x), "median": float(np.median(x)), "q95": float(np.quantile(x, 0.95)),
        "mean": float(np.mean(x)), "max": float(np.max(x)),
    }


def transform(order, i, label, masks, shuffles, swaps):
    if label == MAIN:
        return order[~np.isin(order, masks[i])]
    if label == "de_adj":
        return order[swaps[i]]
    if label == "shuffle":
        return order[shuffles[i]]
    return order


def hits(x, alpha):
    return np.asarray(x) <= alpha


def count(values):
    out = {}
    for alpha in ALPHAS:
        tp, author, uniform = hits(values, alpha).sum(axis=0).tolist()
        out[str(alpha)] = {"tp": tp, "fp_file": author, "fp_uniform": uniform}
    return out


def agreement(a, b):
    out = {}
    for alpha in ALPHAS:
        aa, bb = hits(a, alpha), hits(b, alpha)
        out[str(alpha)] = {
            "n": len(a), "decisions_changed": int((aa != bb).sum()),
            "only_first": int((aa & ~bb).sum()), "only_second": int((~aa & bb).sum()),
        }
    return out


def evaluate_group(raw, seed, geo, label, orders, timing_rows):
    masks, shuffles, swaps = edits()
    num = LABELS.index(label)
    key = slot_key(seed, 6, 384)
    watched = label == MAIN and seed == SEEDS[0]
    stats = {k: [] for k in METHODS}
    conditional = {k: {str(a): [] for a in ALPHAS} for k in METHODS[:2]}
    exact = []
    second = []
    early_work = [[], []]
    base = np.arange(N)
    for i, order in enumerate(orders):
        placed = transform(order, i, label, masks, shuffles, swaps)
        author = transform(base, i, label, masks, shuffles, swaps)
        retained = np.sort(author)
        np.testing.assert_array_equal(np.sort(placed), retained)
        rows = raw[i, retained]
        if watched and i == 0:
            for j in range(5):
                warm = prepare(rows, key, geometry=geo)
                if warm is None:
                    raise ValueError("unexpected invalid pilot geometry")
                warm.monte_carlo(seed=[666000, j])
                warm.monte_carlo(seed=[666000, j], early=True)
                warm.exact_p()
        table, elapsed = timing(prepare, rows, key, geometry=geo)
        if table is None:
            raise ValueError("unexpected invalid pilot geometry")
        if watched:
            timing_rows["prepare"].append(elapsed)
        n = table.m
        reference_seed = [665502, int(seed), i, num]
        null = np.random.default_rng([665503, int(seed), i, num]).permutation(n)
        orderings = (
            table.observed[np.searchsorted(retained, placed)],
            table.observed[np.searchsorted(retained, author)],
            table.observed[null],
        )
        numerators, z = table.simulate(reference_seed, draws=DRAWS)
        sd = float(z.std(ddof=1))
        if not np.isfinite(z).all() or sd < 1e-12:
            raise ValueError("undefined simulated score on the pilot")
        t = np.array([table.score(subset) for subset in orderings])
        stats["analytic"].append(ndtr(-t))
        stats["adjusted"].append([table.gaussian_p(subset) for subset in orderings])
        stats["fitted"].append(ndtr((z.mean() - t) / sd))
        mc = [(1 + np.sum(z >= table.cutoff(subset))) / (DRAWS + 1) for subset in orderings]
        stats["mc"].append(mc)
        if watched:
            rank, elapsed = timing(table.monte_carlo, orderings[0], seed=reference_seed, draws=DRAWS)
            if not rank.complete or rank.pvalue != mc[0]:
                raise AssertionError("inconsistent full Monte Carlo rank")
            timing_rows["full"].append(elapsed)
        for pos, k in enumerate((0, 2)):
            rank, elapsed = timing(
                table.monte_carlo, orderings[k], seed=reference_seed, draws=DRAWS, early=True
            )
            if rank.exceedances != (z[:rank.used] >= table.cutoff(orderings[k])).sum():
                raise AssertionError("the early procedure must use the same draw prefix")
            if not rank.lower <= mc[k] <= rank.pvalue:
                raise AssertionError("invalid interval")
            if any((rank.pvalue <= a) != (mc[k] <= a) for a in ALPHAS):
                raise AssertionError("stopping changed a decision")
            if watched:
                timing_rows[("early_marked", "early_uniform")[pos]].append(elapsed)
            early_work[pos].append(rank.used)
        if label == MAIN:
            for alpha in ALPHAS:
                conditional["analytic"][str(alpha)].append(float((ndtr(-z) <= alpha).mean()))
                adjusted = ndtr(-numerators / np.sqrt(table.variance_numerator))
                conditional["adjusted"][str(alpha)].append(float((adjusted <= alpha).mean()))
            _, v = table.simulate([665504, int(seed), i, num], draws=DRAWS)
            second.append([(1 + np.sum(v >= table.cutoff(subset))) / (DRAWS + 1)
                           for subset in orderings])
        if watched or (seed == SEEDS[0] and geo == "U" and label == "de_adj" and i < 12):
            p, elapsed = timing(table.exact_p, orderings[0])
            if watched:
                timing_rows["exact"].append(elapsed)
            exact.append([p, table.exact_p(orderings[1])])
    report = {
        "seed": seed, "condition": label, "n": COUNT,
        "decisions": {method: count(stats[method]) for method in METHODS},
        "draws_marked": summary(early_work[0]), "draws_uniform": summary(early_work[1]),
    }
    if label == MAIN:
        report["fpr_estimates_over_uniform_orders"] = {
            method: {a: summary(v) for a, v in levels.items()} for method, levels in conditional.items()
        }
        report["second_mc_sample_vs_first"] = {
            name: agreement(np.asarray(second)[:, i], np.asarray(stats["mc"])[:, i])
            for i, name in enumerate(("marked", "file", "uniform"))
        }
    if exact:
        oracle = np.asarray(exact)
        report["exact"] = {
            "n": len(exact),
            "levels": {
                str(alpha): {"tp": int(hits(oracle[:, 0], alpha).sum()),
                             "fp_file": int(hits(oracle[:, 1], alpha).sum())} for alpha in ALPHAS
            },
            "mc_vs_exact": {
                name: agreement(np.asarray(stats["mc"])[:len(oracle), i], oracle[:, i])
                for i, name in enumerate(("marked", "file"))
            },
            "p_marked": oracle[:, 0].tolist(),
            "p_file": oracle[:, 1].tolist(),
        }
    return report, {k: np.asarray(v) for k, v in stats.items()}


def evaluate(raw, geo, previous):
    timing_rows = {k: [] for k in DURATION}
    records, values = [], {}
    for seed in SEEDS:
        key = slot_key(seed, 6, 384)
        orders = [mark(x, key, geometry=geo) for x in raw["en"]]
        if any(o is None for o in orders):
            raise AssertionError("unexpected pilot refusal")
        for label in LABELS:
            field = "de" if label.startswith("de") else "en"
            report, stats = evaluate_group(raw[field], seed, geo, label, orders, timing_rows)
            for alpha in ALPHAS:
                original = previous[seed, geo + "_linear6", label, alpha]
                analytic = report["decisions"]["analytic"][str(alpha)]
                if analytic["tp"] != original["tp"] or analytic["fp_file"] != original["fp"]:
                    raise ArithmeticError("H8 pilot counts differ")
            records.append(report)
            values[seed, label] = stats
            print(geo, seed, label, "MC", report["decisions"]["mc"]["0.01"], flush=True)
    time = {k: summary(v) for k, v in timing_rows.items()}
    means = {}
    for label in LABELS:
        means[label] = {}
        for alpha in ALPHAS:
            arrays = {method: np.concatenate([hits(values[s, label][method], alpha) for s in SEEDS])
                      for method in METHODS}
            level = {k: {
                "tpr": float(x[:, 0].mean()), "fpr_file": float(x[:, 1].mean()),
                "fpr_uniform": float(x[:, 2].mean())
            } for k, x in arrays.items()}
            level["mc_minus_analytic"] = paired_delta(
                arrays["mc"][:, 0], arrays["analytic"][:, 0], np.tile(np.arange(COUNT), len(SEEDS))
            )
            means[label][str(alpha)] = level
    passed = {
        "minimal_delete_loss": means[MAIN]["0.01"]["mc_minus_analytic"]["delta"] >= -0.10,
        "minimal_swap_loss": means["de_adj"]["0.01"]["mc_minus_analytic"]["delta"] >= -0.10,
        "shuffle": means["shuffle"]["0.01"]["mc"]["tpr"] <= 0.05,
        "early_speed": time["early_uniform"]["median"] < 3,
        "full_speed": time["full"]["median"] < 25,
        "early_decisions_exact": True,
    }
    return {
        "means": means, "records": records, "cpu_ms": time,
        "checks": passed, "eligible": all(passed.values()),
    }


def run(cache):
    if not (HERE / "synthetic.json").exists():
        raise ValueError("verify the synthetic checks before evaluating on text")
    raw = {name: np.load(cache / (name + ".npy"), allow_pickle=False)[:COUNT*N].reshape(COUNT, N, 384)
           for name in ("en", "de")}
    original = json.loads((HERE.parent / "fractional" / "pilot.json").read_text())
    baseline = {(r["seed"], r["method"], r["condition"], r["alpha"]): r
                for r in original["results"]}
    return {
        "n_lists": COUNT, "seeds": SEEDS, "reference_draws": DRAWS, "h8_reproduced": True,
        "geometry": {g: evaluate(raw, g, baseline) for g in ("U", "R")},
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    output = run(args.cache)
    args.output.write_text(json.dumps(output, indent=2, allow_nan=False) + "\n")
