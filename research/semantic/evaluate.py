"""H1b evaluation on disjoint source rows. Run once per corpus."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from controls import BestTransitions, Controls, same_order, transition_table
from wassermark.evaluation import (
    empirical_threshold,
    mcnemar_exact,
    paired_delta,
    rank_auc,
    rate,
)

SEEDS = (2027, 2039, 2053)
LENGTHS = (12, 8, 16)
CUTS = {"multi30k": 16_000, "paws": 12_000}
FIELDS = {"multi30k": ("en", "de", "fr", "alt"), "paws": ("en", "para")}


def groups(x, n, cut):
    """Split by source before building fixed-length lists, discard tails."""
    cal = x[:cut // n * n]
    test = x[cut:cut + (len(x) - cut) // n * n]
    return np.concatenate([cal, test]).reshape(-1, n, x.shape[-1])


def edits(count, n):
    rng = np.random.default_rng([8867, n])
    shuffle = rng.random((count, n)).argsort(axis=1)
    keep = rng.random((count, n)).argsort(axis=1)[:, :3 * n // 4]
    return shuffle, np.sort(keep, axis=1)


def conditions(data):
    count, n, _ = data["en"].shape
    shuffle, keep = edits(count, n)
    identity = np.broadcast_to(np.arange(n), (count, n))
    for label, x in data.items():
        yield label, x, identity, None
    yield "shuffle", data["en"], shuffle, None
    for label in ("en", "de", "para"):
        if label in data:
            yield f"drop_{label}", same_order(data[label], keep), identity[:, :keep.shape[1]], keep


def edit_orders(orders, null_order, keep, ncal):
    ntest, n = orders["whiten"].shape
    if keep is None:
        return {k: same_order(perm, null_order[ncal:]) for k, perm in orders.items()}
    # A key-independent sample of the original source IDs is deleted. Remap
    # surviving IDs to rows in the reduced matrix with no knowledge of the key.
    size = keep.shape[1]
    mapping = np.full((ntest, n), -1)
    mapping[np.arange(ntest)[:, None], keep[ncal:]] = np.arange(size)
    result = {}
    for method, perm in orders.items():
        ranks = np.take_along_axis(mapping, perm, axis=1)
        result[method] = ranks[ranks >= 0].reshape(ntest, size)
    return result


def compare(scores0, scores1, ncal, label, base_cal):
    """Yield hit vectors from pre-specified p-values or calibration rows."""
    for method in scores0:
        null, ap0, abst0 = scores0[method]
        marked, ap1, abst1 = scores1[method]
        if method == "field" and not np.allclose(null[ncal:], marked, atol=1e-10, rtol=0):
            raise AssertionError("SemField aggregate depends on the permutation")
        frozen = base_cal[method]
        auc = rank_auc(marked, null[ncal:])
        for alpha in (0.01, 0.001):
            policies = [("empirical", null[:ncal])]
            if label in ("de", "fr", "para", "alt"):
                policies.append(("frozen_en", frozen))
            if ap0 is not None:
                policies.append(("naive" if method == "raw" else "analytic", None))
            for policy, cal in policies:
                if cal is None:
                    threshold = None
                    fp, tp = ap0[ncal:] <= alpha, ap1 <= alpha
                elif 1 / (len(cal) + 1) > alpha:
                    # No value above all calibration rows could reach this level.
                    continue
                else:
                    threshold = empirical_threshold(cal, alpha)
                    fp, tp = null[ncal:] > threshold, marked > threshold
                yield {
                    "method": method, "policy": policy, "alpha": alpha,
                    "ncal": 0 if cal is None else len(cal), "threshold_gt": threshold,
                    "abstain_null": int(abst0[ncal:].sum()), "abstain_pos": int(abst1.sum()),
                    "auc": auc,
                }, fp, tp


def counts(fp, tp):
    assert len(fp) == len(tp)
    out = {"n_test": len(fp)}
    for name, mask in [("fp", fp), ("tp", tp)]:
        r = rate(mask.sum(), len(mask))
        out.update({
            name: r["k"], name + "r": r["estimate"],
            name + "r_lo": r["lo"], name + "r_hi": r["hi"],
        })
        if name == "fp":
            out["fpr_upper95_one_sided"] = r["upper_one_sided"]
    return out


def evaluate(root, output, dataset):
    source = root / dataset
    manifest = json.loads((source / "manifest.json").read_text())
    cut = CUTS[dataset]
    data = {field: np.load(source / f"{field}.npy", mmap_mode="r") for field in FIELDS[dataset]}
    if not all(x.shape == (manifest["n"], 384) for x in data.values()):
        raise ValueError("Missing or incomplete cached rows")
    dp = BestTransitions(transition_table())
    summary = {"input": manifest, "cut": cut, "sizes": {}, "paired_primary": {}}
    rows = []
    for n in LENGTHS:
        input_rows = {field: groups(x, n, cut) for field, x in data.items()}
        ncal = cut // n
        ntest = len(input_rows["en"]) - ncal
        summary["sizes"][n] = {
            "calibration": ncal, "test": ntest,
            "unused": manifest["n"] - n * (ncal + ntest),
        }
        for seed in SEEDS:
            comparator = Controls(seed, 384, dp)
            orders = comparator.permutations(input_rows["en"][ncal:])
            for label, x, null_order, keep in conditions(input_rows):
                altered = edit_orders(orders, null_order, keep, ncal)
                scores0, ratios = comparator.score(x, {k: null_order for k in orders})
                scores1, _ = comparator.score(x[ncal:], altered)
                if seed == SEEDS[0] and label == "en":
                    summary["sizes"][n]["sigma_ratio_quantiles_0_05_50_95_100"] = (
                        np.quantile(ratios[ncal:], [0.0, 0.05, 0.5, 0.95, 1.0]).tolist()
                    )
                if label == "en":
                    base_cal = {k: score[:ncal] for k, (score, _, _) in scores0.items()}
                paired = {}
                for params, fp, tp in compare(scores0, scores1, ncal, label, base_cal):
                    row = {
                        "dataset": dataset, "n": n, "seed": seed,
                        "condition": label, "n_observed": x.shape[1],
                        **params, **counts(fp, tp),
                    }
                    rows.append(row)
                    if params["policy"] == "empirical" and params["alpha"] == 0.01:
                        paired[params["method"]] = tp
                if seed == 2027 and n == 12 and label == "de":
                    ids = range(ntest)
                    for name, other in paired.items():
                        if name != "whiten":
                            summary["paired_primary"][name] = {
                                "bootstrap": paired_delta(paired["whiten"], other, ids),
                                "mcnemar": mcnemar_exact(paired["whiten"], other, ids),
                                "primary": name == "assign",
                            }
                print(dataset, n, seed, label, int(paired["whiten"].sum()), "/", ntest, flush=True)
        del input_rows
    with (output / f"{dataset}.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            writer.writerow({
                k: (f"{v:.10g}" if isinstance(v, float) and k != "threshold_gt" else v)
                for k, v in row.items()
            })
    (output / f"{dataset}.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("dataset", choices=list(CUTS))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    evaluate(args.cache, args.output, args.dataset)
