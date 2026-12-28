"""H1c-d. Key-conditional controls, pairwise angles and fixed-input simulations."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter_ns

import numpy as np

from wassermark.evaluation import paired_delta, rate
from wassermark.semantic import detect_order, inversion_pvalue, order_key, watermark_order


def centered_svd(row):
    x = np.asarray(row, dtype=np.float64)
    n = len(x)
    u, s, vt = np.linalg.svd(x - x.mean(axis=0), full_matrices=False)
    if n < 2 or n - 1 > x.shape[1] or s[n - 2] <= max(1e-6 * s[0], 1e-12):
        return None
    return u[:, :n - 1], s[:n - 1], vt[:n - 1]


def factor(row, q):
    parts = centered_svd(row)
    if parts is None:
        return None
    u, s, vt = parts
    return u * s ** (1 - q), vt


def inv_count(scores):
    """Count inversions columnwise without allocating a n x n x m tensor."""
    n = len(scores)
    count = np.zeros(scores.shape[1:], dtype=np.int32)
    for i in range(1, n):
        count += np.count_nonzero(scores[:i] > scores[i], axis=0).astype(np.int32)
    return count


def order(row, g, q):
    if q in (0, 1):
        return watermark_order(row, g, whiten=bool(q))
    parts = factor(row, q)
    if parts is None:
        return np.arange(len(row))
    a, vt = parts
    scores = a @ (vt @ g)
    if min(np.diff(np.sort(scores))) <= 1e-10 * max(1, np.max(abs(scores))):
        return np.arange(len(row))
    return np.argsort(scores)


def test(row, g, q, rng, draws=9999):
    """Randomization p over iid Gaussian controls for q=0 and q=1/2."""
    if q == 1:
        return detect_order(row, g).pvalue
    parts = factor(row, q)
    if parts is None:
        return 1.0
    a, vt = parts
    observed = a @ (vt @ g)
    if min(np.diff(np.sort(observed))) <= 1e-10 * max(1, np.max(abs(observed))):
        return 1.0
    count = inv_count(observed[:, None])[0]
    controls = a @ rng.standard_normal((a.shape[1], draws))
    return (1 + int((inv_count(controls) <= count).sum())) / (draws + 1)


def angle_and_rate(x, x2, q, rng, draws=5000):
    """A shared Gaussian direction couples the scores before and after the edit."""
    a, vt = factor(x, q)
    b, wt = factor(x2, q)
    n = len(x)
    left, right = np.triu_indices(n, k=1)
    whole = np.concatenate((a @ vt, b @ wt), axis=0)
    # The joint Gram matrix is sufficient for the law of all scores.
    u, s, _ = np.linalg.svd(whole, full_matrices=False)
    compact = u * s
    first, second = np.split(compact, 2)
    dx = first[left] - first[right]
    dy = second[left] - second[right]
    cosines = np.sum(dx * dy, axis=1) / (
        np.linalg.norm(dx, axis=1) * np.linalg.norm(dy, axis=1)
    )
    estimate = np.arccos(np.clip(cosines, -1, 1)).mean() / np.pi
    z = compact @ rng.standard_normal((len(compact), draws))
    before = z[left] > z[right]
    after = z[left + n] > z[right + n]
    return estimate, np.mean(before != after)


def gradient_mc():
    """Random-key p-values for a fixed gradient using a shared reference pool."""
    n = 10
    rng = np.random.default_rng(2027)
    x = rng.normal(0.0, 0.005, size=(n, 64))
    x[:, 0] = 1
    x[:, 1] = np.linspace(-1, 1, n)
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    live = rng.standard_normal((64, 20_000))
    reference = rng.standard_normal((64, 9999))
    output = {}
    for q in (0, 0.5):
        a, vt = factor(x, q)
        controls = np.sort(inv_count(a @ (vt @ reference)))
        observed = inv_count(a @ (vt @ live))
        p = (1 + controls.searchsorted(observed, side="right")) / (len(controls) + 1)
        output[q] = {
            "p_min_live": float(p.min()),
            "false_positives_1pct": int((p <= 0.01).sum()),
            "false_positives_0.1pct": int((p <= 0.001).sum()),
            "live": len(p), "controls": len(controls),
        }
    return output


def time_summary(values):
    return {
        "median_ms": float(np.median(values) / 1e6),
        "p95_ms": float(np.quantile(values, 0.95) / 1e6),
    }


def power(data, is_pilot):
    rng = np.random.default_rng(93781)
    n = 12
    cut = 0 if is_pilot else 16_000
    count = len(data["en"])
    documents = (count - cut) // n
    g = order_key(2027, 384)
    deletion_rng = np.random.default_rng([8867, n])
    total = cut // n + documents
    deletion_rng.random((total, n))  # shuffle draws in H1b
    keep = np.sort(deletion_rng.random((total, n)).argsort(axis=1)[:, :9], axis=1)[cut // n:]
    out = {"lists": documents, "results": {}}
    grouped = {k: v[cut:cut + n * documents].reshape(-1, n, 384) for k, v in data.items()}
    models = (0, 0.5, 1)
    success = True
    pair = {}
    for q in models:
        for i in range(3):
            test(grouped["de"][i], g, q, rng)
        scenarios = ("en", "de", "drop_de")
        p = {label: [[], []] for label in scenarios}
        durations = []
        mark_times = []
        for i in range(documents):
            start = perf_counter_ns()
            selected = order(grouped["en"][i], g, q)
            mark_times.append(perf_counter_ns() - start)
            for label in scenarios:
                if label == "drop_de":
                    null = grouped["de"][i][keep[i]]
                    marked = grouped["de"][i][selected[np.isin(selected, keep[i])]]
                else:
                    null = grouped[label][i]
                    marked = null[selected]
                for kind, row in enumerate((null, marked)):
                    start = perf_counter_ns()
                    val = test(row, g, q, rng)
                    elapsed = perf_counter_ns() - start
                    p[label][kind].append(val)
                    if label == "de":
                        durations.append(elapsed)
        summary = {
            "detect": time_summary(durations), "embed": time_summary(mark_times),
            "controls": 0 if q == 1 else 9999,
        }
        for label in scenarios:
            null, marked = np.array(p[label])
            summary[label] = {}
            for alpha in (0.01, 0.001):
                summary[label][alpha] = {
                    "fpr": rate((null <= alpha).sum(), documents),
                    "tpr": rate((marked <= alpha).sum(), documents),
                }
                if alpha == 0.01 and label == "de":
                    pair[q] = marked <= alpha
        out["results"][q] = summary
        success &= bool(summary["detect"]["p95_ms"] < 100 and pair[q].mean() >= 0.4)
    if is_pilot:
        out["passed"] = success
    else:
        out["paired_against_full"] = {
            q: paired_delta(pair[q], pair[1], range(documents)) for q in (0, 0.5)
        }
    return out


def angles(data):
    rng = np.random.default_rng(52036)
    groups = {k: v[:84 * 12].reshape(84, 12, 384) for k, v in data.items()}
    output = {"lists": 84, "draws_per_list": 5000}
    passed = True
    for label in ("de", "alt"):
        output[label] = {}
        for q in (0, 0.5, 1):
            values = np.array([
                angle_and_rate(x, y, q, rng)
                for x, y in zip(groups["en"], groups[label], strict=True)
            ])
            output[label][q] = {
                "angles": float(values[:, 0].mean()),
                "simulation": float(values[:, 1].mean()),
                "mean_absolute_difference": float(abs(values[:, 0] - values[:, 1]).mean()),
            }
            passed &= bool(abs(values[:, 0].mean() - values[:, 1].mean()) < 0.01)
    output["passed"] = passed
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("dataset", choices=["pilot", "multi30k"])
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    pilot = args.dataset == "pilot"
    fields = ("en", "de", "alt") if pilot else ("en", "de")
    data = {
        field: np.load(args.cache / args.dataset / f"{field}.npy", mmap_mode="r")
        for field in fields
    }
    out = {}
    if pilot:
        out["gradient"] = gradient_mc()
        out["angles"] = angles(data)
    else:
        precheck = json.loads((args.output / "geometry_pilot.json").read_text())
        if not precheck["power"]["passed"]:
            raise RuntimeError("H1c pilot failed")
    out["power"] = power(data, pilot)
    (args.output / f"geometry_{args.dataset}.json").write_text(json.dumps(out, indent=2) + "\n")
