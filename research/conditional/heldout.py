"""H10c. Compare fixed-key conditional ranks to the H8 analytic cutoff.

Use only the second half of the frozen H5c splits. No empirical fitting,
supervised score tables or threshold estimates enter this calculation.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.special import ndtr

from research.assignment.design import attacks, lang_id
from research.assignment.heldout import read
from wassermark.assignment import slot_key
from wassermark.conditional import prepare
from wassermark.evaluation import mcnemar_exact, paired_delta, rate
from wassermark.fractional import mark

HERE = Path(__file__).parent
KEY = 2027
N = 12
GEOMETRIES = ("U", "R")
SCENARIOS = ("en", "trans", "trans_delete", "trans_swap", "en_shuffle")
METHODS = ("analytic", "adjusted", "mc")
DRAWS = 9999
TRIALS = ("marked", "file", "uniform")
COUNTS = {"rus": 6000, "qqp": 1500}


def scenario_design(lang, total):
    """Prepare full plans before slicing, including the calibration half."""
    whole = attacks(lang, N, total)
    return {s: whole[s.partition("_")[2] or "none"] for s in SCENARIOS}


def scenario_indices(plan, i, order):
    """The same retained source IDs in positive and negative order."""
    keep = plan.keep[i]
    pos = plan.positions[i]
    indices = np.flatnonzero(keep)
    negative = np.arange(len(indices))[pos]
    if order is None:
        return indices, None, negative
    marked = np.searchsorted(indices, order[keep[order]][pos])
    if not np.array_equal(np.sort(marked), np.arange(len(indices))):
        raise AssertionError("positive and control must share all items")
    return indices, marked, negative


def trial(rows, key, geometry, marked, file, seed, *, draws=DRAWS):
    """Scores use canonical order internally. Explicit inputs refer to rows."""
    table = prepare(rows, key, geometry=geometry)
    out = np.ones((len(METHODS), len(TRIALS)))
    abstain = np.ones(len(TRIALS), dtype=bool)
    if table is None:
        return out, abstain
    uniform = np.random.default_rng([665506, *seed]).permutation(len(rows))
    references = table.simulate([665505, *seed], draws=draws)[1]
    for j, order in enumerate((marked, file, uniform)):
        if order is None:
            continue
        selected = table.observed[order]
        z = table.score(selected)
        if not np.isfinite(z):
            continue
        abstain[j] = False
        out[0, j] = ndtr(-z)
        out[1, j] = table.gaussian_p(selected)
        hits = np.count_nonzero(references >= table.cutoff(selected))
        out[2, j] = (1 + hits) / (draws + 1)
    return out, abstain


def evaluate(data, lang, *, draws=DRAWS, log_every=500):
    """Evaluate every test list including any encoder or reader abstentions."""
    if data.ndim != 3 or data.shape[1] != 2 or len(data) % (2 * N):
        raise ValueError("need two equally sized splits of 12 pairs per list")
    groups = data.reshape(-1, N, 2, data.shape[-1])
    start = len(groups) // 2
    plans = scenario_design(lang, len(groups))
    key = slot_key(KEY, 6, data.shape[-1])
    shape = (len(GEOMETRIES), len(SCENARIOS), start)
    pval = np.empty((*shape, len(METHODS), len(TRIALS)))
    skips = np.empty((*shape, len(TRIALS)), dtype=bool)
    unmarked = np.empty((len(GEOMETRIES), start), dtype=bool)
    for k, item in enumerate(groups[start:]):
        if log_every and k % log_every == 0:
            print(lang, "test list", k, "of", start, flush=True)
        i = k + start
        for g, geometry in enumerate(GEOMETRIES):
            order = mark(item[:, 0], key, geometry=geometry)
            unmarked[g, k] = order is None
            for j, (scenario, plan) in enumerate(plans.items()):
                field = int(scenario.startswith("trans"))
                ids, marked, file = scenario_indices(plan, i, order)
                rows = item[ids, field]
                pval[g, j, k], skips[g, j, k] = trial(
                    rows, key, geometry, marked, file, [lang_id(lang), i, j], draws=draws
                )
    if not np.isfinite(pval).all() or pval.min() < 0 or pval.max() > 1:
        raise ArithmeticError("invalid p-values")
    return pval, skips, unmarked


def compare(decisions, *, draws=5000):
    """One vote per source. The two controls have different interpretations."""
    ids = np.arange(len(decisions))
    out = {
        method: {
            trial_name: rate(int(hit.sum()), len(hit))
            for trial_name, hit in zip(TRIALS, decisions[:, j].T, strict=True)
        }
        for j, method in enumerate(METHODS)
    }
    analytic, mc = decisions[:, 0], decisions[:, 2]
    uniform_delta = float(mc[:, 2].mean() - analytic[:, 2].mean())
    file_delta = float(mc[:, 1].mean() - analytic[:, 1].mean())
    out["mc_minus_analytic"] = {
        "tpr": paired_delta(mc[:, 0], analytic[:, 0], ids, seed=42, draws=draws),
        "mcnemar": mcnemar_exact(mc[:, 0], analytic[:, 0], ids),
        "uniform_fpr": uniform_delta,
        "file_fpr": file_delta,
    }
    return out


def summarize(lang, pval, skips, unmarked, *, boot=5000):
    report = {}
    for g, geometry in enumerate(GEOMETRIES):
        data = {}
        for j, scenario in enumerate(SCENARIOS):
            data[scenario] = {
                "abstain": dict(zip(TRIALS, skips[g, j].sum(axis=0).tolist(), strict=True)),
                **{str(alpha): compare(pval[g, j] <= alpha, draws=boot) for alpha in (0.01, 0.001)},
            }
        report[geometry] = {"mark_abstain": int(unmarked[g].sum()), "results": data}
    primary = None
    if lang == "rus":
        d = report["U"]["results"]["trans_delete"]["0.01"]["mc_minus_analytic"]
        checks = {
            "gain_two_points": d["tpr"]["delta"] >= 0.02 - 1e-14,
            "positive_interval": d["tpr"]["lo"] > 0,
            "mcnemar": d["mcnemar"]["p"] < 0.05,
            "comparable_uniform_fpr": abs(d["uniform_fpr"]) <= 0.005 + 1e-14,
        }
        primary = {"passed": all(checks.values()), "checks": checks}
    return report, primary


def run(cache, private, output, lang):
    data, checksum = read(cache, lang)
    if len(data) != COUNTS[lang] * 2 * N:
        raise ValueError("unexpected test sample size")
    start = perf_counter()
    p, skips, unmarked = evaluate(data, lang)
    elapsed = perf_counter() - start
    private.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(private / f"h10-{lang}.npz", p=p, skips=skips, unmarked=unmarked)
    summary, primary = summarize(lang, p, skips, unmarked)
    report = {
        "language": lang, "lists": COUNTS[lang], "key": KEY, "items": N, "draws": DRAWS,
        "embeddings_sha256": checksum,
        "pvalues_sha256": hashlib.sha256(np.asarray(p, dtype="<f8").tobytes()).hexdigest(),
        "primary": primary, "geometry": summary,
    }
    output.mkdir(parents=True, exist_ok=True)
    (output / f"{lang}.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(lang, "seconds", round(elapsed, 2), "primary", primary, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("private", type=Path)
    parser.add_argument("--out", type=Path, default=HERE / "results")
    parser.add_argument("--languages", nargs="+", choices=COUNTS, default=list(COUNTS))
    options = parser.parse_args()
    for language in options.languages:
        run(options.cache, options.private, options.out, language)
