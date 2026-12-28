"""Paired quality checks on the disjoint H4.4 evaluation only."""

import numpy as np

from wassermark.evaluation import paired_delta


def quality(original, selected, metadata):
    """Compare selected source variants with a uniform draw from the same pool.

    Means and intervals first average the per-item values within each list.
    Digit retention uses only rows with at least one numeric string.
    """
    if metadata is None or metadata["ids"].shape != original.shape[:2]:
        raise ValueError("need one source ID per original phrase")
    ids = metadata["ids"]
    if len(np.unique(ids)) != ids.size or ids.min() < 480:
        raise ValueError("unexpected duplicate or pilot source")
    measures = {
        "cosine": np.einsum("nlkd,nld->nlk", original, metadata["source"]),
        "lexical_f1": metadata["f1"],
        "digit_retention": metadata["numbers"],
    }
    groups = {}
    for (k, seed, method), choices in selected.items():
        groups.setdefault((k, method), []).append((seed, choices))
    results = {}
    for (k, method), runs in groups.items():
        output = {}
        for label, scores in measures.items():
            n, units = scores.shape[:2]
            subset = scores[:, :, :k]
            finite = np.isfinite(subset)
            if np.any(finite != finite[:, :, :1]):
                raise ValueError("missingness must be determined by the source")
            counts = finite[:, :, 0].sum(axis=1)
            usable = counts > 0
            if usable.sum() < 2:
                raise ValueError("too few source lists for a quality interval")
            expected = np.nansum(subset[usable], axis=(1, 2)) / (k * counts[usable])
            observed = []
            for _, choices in runs:
                chosen = subset[np.arange(n)[:, None], np.arange(units), choices]
                observed.append(np.nansum(chosen[usable], axis=1) / counts[usable])
            value = np.mean(observed, axis=0)
            output[label] = {
                "chosen": float(value.mean()),
                "uniform": float(expected.mean()),
                "chosen_minus_uniform": paired_delta(value, expected, np.flatnonzero(usable)),
                "units_with_measure": int(counts.sum()),
            }
        output["within_quality_limits"] = bool(
            output["cosine"]["chosen_minus_uniform"]["delta"] >= -0.02
            and output["lexical_f1"]["chosen_minus_uniform"]["delta"] >= -0.03
        )
        results.setdefault(str(k), {})[method] = output
    return results
