"""XQuAD article-level matched experiment. See XQUAD.md before running."""
from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from functools import lru_cache
import json
from pathlib import Path
from time import process_time

import numpy as np
from scipy.special import ndtr

from research.assignment.analysis import rank_cdf, reference
from research.assignment.batch import distinct, optimal
from research.assignment.design import attacks, rng
from wassermark import assignment, fractional, semantic
from wassermark.assignment import slot_key
from wassermark.evaluation import paired_delta
from wassermark.smooth import smooth_log, smooth_root

from .xquad_data import LANGUAGES, N, embeddings

FIXED = (2027, 2039, 2053)
RANDOM = 128
ALPHAS = (0.01, 0.001)
H8 = {"U_linear6": ("U", "linear"), "R_linear6": ("R", "linear"), "U_step6": ("U", "step")}
H5 = {"M_dp": "ma1", "W_dp": "iid"}
METHODS = (*H8, *H5, "white_rank", "raw_rank", "raw_naive", "raw_trend")
VIEWS = ("marked", "author", "random", "length", "other_key", "shuffled")
SCENARIOS = ("none", "delete", "swap")
K = 6
MC = 3999


@dataclass
class Layout:
    order: np.ndarray
    ok: np.ndarray


def keys(article, d, draws=RANDOM):
    maximum = 2 ** 63 - 1
    seeds = [*FIXED, *rng(91081, article).integers(maximum, size=draws)]
    wrong = rng(91082, article).integers(maximum, size=len(seeds))
    assert len(set([*seeds, *wrong])) == 2 * len(seeds)
    return np.stack([slot_key(int(seed), N, d) for seed in (*seeds, *wrong)])


@lru_cache(maxsize=1)
def masks():
    return attacks("xqd", N, 48)


def orders_for(x, g):
    """Mark once per English article, then retain fixed item IDs on all views."""
    count = len(g)
    base = np.broadcast_to(np.arange(N), (count, N))
    out = {}
    u, r = fractional.represent(x), fractional.represent(x, "R")
    for name, (geometry, shape) in H8.items():
        rows = u if geometry == "U" else r
        if rows is None:
            out[name] = Layout(base, np.zeros(count, bool))
            continue
        selected = np.stack([fractional.place_rows(rows, key[:K], shape) for key in g])
        # Each linear score denominator depends only on these projected features.
        pos = fractional.position_map(N, K, shape)
        c = pos - pos.mean(axis=0)
        if geometry == "U":
            valid = np.ones(count, bool)
        else:
            gram = rows @ rows.T
            var = np.einsum("bij,ij->b", gram[selected[:, :, None], selected[:, None, :]], c @ c.T)
            # Direct fallback in degenerate cases avoids cancellation in a Gram form.
            for j in np.flatnonzero(var <= 1e-10):
                var[j] = np.linalg.norm(c.T @ rows[selected[j]]) ** 2
            valid = var > 1e-24
        out[name] = Layout(np.where(valid[:, None], selected, base), valid)
    w = assignment.transform(x)
    for name, profile in H5.items():
        if w is None:
            out[name] = Layout(base, np.zeros(count, bool))
        else:
            scores = (w @ g.transpose(0, 2, 1)) @ smooth_root(N, profile)
            columns, valid = optimal(scores)
            out[name] = Layout(np.where(valid[:, None], columns.argsort(axis=1), base), valid)
    raw = g[:, 0] @ (x - x.mean(axis=0)).T
    valid = distinct(raw)
    out["raw_rank"] = Layout(np.where(valid[:, None], raw.argsort(axis=1), base), valid)
    out["raw_naive"] = out["raw_trend"] = out["raw_rank"]
    if w is None:
        out["white_rank"] = Layout(base, np.zeros(count, bool))
    else:
        z = (g[:, 0] @ w.T) * np.sqrt(1 - 1 / N)
        valid = distinct(z)
        out["white_rank"] = Layout(np.where(valid[:, None], z.argsort(axis=1), base), valid)
    for layout in out.values():
        assert np.array_equal(np.sort(layout.order, axis=1), base)
    return out


def arrangements(article, lengths, layouts, scenario):
    """Rows in the retained, original-language ID basis; shape (views,keys,m)."""
    plan = masks()[scenario]
    keep = plan.keep[article]
    positions = plan.positions[article]
    retained = np.flatnonzero(keep)
    inverse = keep.cumsum() - 1
    m = len(retained)
    count = len(layouts["U_linear6"].order) // 2

    def apply(order):
        order = np.broadcast_to(order, (count, N))
        result = order[keep[order]].reshape(count, m)[:, positions]
        if not (np.sort(result, axis=1) == retained).all():
            raise ArithmeticError("different source IDs survived")
        return inverse[result]

    random = apply(rng(91083, article).permutation(N))
    author = apply(np.arange(N))
    length = apply(np.argsort(lengths, kind="stable"))
    shuffler = rng(91084, article).permuted(np.broadcast_to(np.arange(m), (count, m)), axis=1)
    out = {}
    for method, layout in layouts.items():
        chosen = apply(layout.order[:count])
        wrong = apply(layout.order[count:])
        shuffled = np.take_along_axis(chosen, shuffler, axis=1)
        out[method] = np.stack([chosen, author, random, length, wrong, shuffled])
        if not (np.sort(out[method], axis=-1) == np.arange(m)).all():
            raise ArithmeticError("invalid permutation")
    return retained, out


def ordered(values, orders):
    return values[np.arange(len(values))[None, :, None], orders]


def denominator(c, rows, orders):
    """Frobenius norm of the sum of rank-one terms, without a 4D feature tensor."""
    gram = rows @ rows.T
    reindexed = gram[orders[..., :, None], orders[..., None, :]]
    var = np.einsum("...ij,ij->...", reindexed, c @ c.T)
    for a, b in zip(*np.where(var <= 1.e-10), strict=True):
        var[a, b] = np.linalg.norm(c.T @ rows[orders[a, b]]) ** 2
    return np.sqrt(var)


def zfrac(x, g, orders, geometry, shape):
    rows = fractional.represent(x, geometry)
    if rows is None:
        return np.full(orders.shape[:-1], np.nan)
    c = fractional.position_map(len(x), K, shape)
    c -= c.mean(axis=0)
    den = (np.full(orders.shape[:-1], np.linalg.norm(c)) if geometry == "U"
           else denominator(c, rows, orders))
    projected = rows @ g[:, :K].transpose(0, 2, 1)
    num = np.einsum("...ik,ik->...", ordered(projected, orders), c)
    return np.divide(num, den, out=np.full_like(num, np.nan), where=den > 1e-12)


def projection_controls(x, seed):
    """Simulate raw Gaussian directions in the row span, exactly in distribution."""
    u, s, _ = np.linalg.svd(x - x.mean(axis=0), full_matrices=False)
    return (u * s @ rng(*seed).standard_normal((len(x), MC))).T


def ranks(values, orders, controls=None):
    """Count inversions in observed and simulated scores for many orders."""
    n = values.shape[1]
    i, j = np.triu_indices(n, k=1)
    z = ordered(values, orders)
    count = (z[..., i] > z[..., j]).sum(-1)
    valid = distinct(values)
    count[:, ~valid] = -1
    naive = np.where(count >= 0, rank_cdf(n)[count], np.nan)
    if controls is None:
        return count, naive, None
    if not valid.any():
        return count, naive, np.full_like(naive, np.nan)
    if not distinct(controls).all():
        # This is vanishingly rare on a full-rank input. A reference tie should
        # never be counted as an inversion in an order-dependent direction.
        dist = np.full_like(naive, np.nan)
        for a, b in zip(*np.where(count >= 0), strict=True):
            view = controls[:, orders[a, b]]
            inv = (view[:, i] > view[:, j]).sum(axis=1)
            dist[a, b] = (1 + (inv <= count[a, b]).sum()) / (1 + len(controls))
        return count, naive, dist
    # Inversions are disagreements between two sign vectors, indexed here by
    # *source ID pair*. Products of signs are exactly representable in float32.
    lookup, index = np.unique(orders.reshape(-1, n), axis=0, return_inverse=True)
    loc = np.argsort(lookup, axis=-1)
    sign_order = np.where(loc[:, i] < loc[:, j], 1, -1).astype(np.float32)
    sign_keys = np.where(controls[:, i] < controls[:, j], 1, -1).astype(np.float32)
    distances = (len(i) - sign_order @ sign_keys.T) / 2
    threshold = count.ravel()
    hits = np.sum(distances[index.reshape(-1)] <= threshold[:, None], axis=1)
    p = (1 + hits.reshape(count.shape)) / (1 + len(controls))
    p[:, ~valid] = np.nan
    return count, naive, p


def read_all(x, g, orders, mcseed):
    """Compute p-values and retain NaNs internally for explicit abstentions."""
    out = {}
    for name, settings in H8.items():
        out[name] = ndtr(-zfrac(x, g, orders[name], *settings))
    w = assignment.transform(x)
    unavailable = np.full(orders["W_dp"].shape[:-1], np.nan)
    for name, profile in H5.items():
        if w is None:
            out[name] = unavailable.copy()
            continue
        table = (w @ g.transpose(0, 2, 1)) @ smooth_root(N, profile)
        score = smooth_log(ordered(table, orders[name]), profile)
        out[name] = assignment.calibrated_pvalue(score, reference(len(x), N, profile))
    if w is None:
        out["white_rank"] = unavailable.copy()
    else:
        values = (g[:, 0] @ w.T) * np.sqrt(1 - 1 / len(x))
        _, out["white_rank"], _ = ranks(values, orders["white_rank"])
    raw = g[:, 0] @ (x - x.mean(axis=0)).T
    _, out["raw_naive"], out["raw_rank"] = ranks(
        raw, orders["raw_rank"], projection_controls(x, mcseed),
    )
    trend = np.arange(len(x)) - (len(x) - 1) / 2
    denom = denominator(trend[:, None], x, orders["raw_trend"])
    num = ordered(raw, orders["raw_trend"]) @ trend
    out["raw_trend"] = ndtr(-np.divide(num, denom, out=np.full_like(num, np.nan),
                                       where=denom > 1.e-12))
    return out


def article_results(article, x, lengths, draws=RANDOM):
    g = keys(article, x.shape[-1], draws)
    layouts = orders_for(x[0], g)
    count = len(g) // 2
    result = {}
    for scenario in SCENARIOS:
        retained, orders = arrangements(article, lengths, layouts, scenario)
        for lang, observed in enumerate(x):
            mcseed = (91085, article, lang, len(retained))
            pvals = read_all(observed[retained], g[:count], orders, mcseed)
            for name in METHODS:
                pvals[name][0, ~layouts[name].ok[:count]] = np.nan
                pvals[name][-1, ~layouts[name].ok[:count]] = np.nan
            result[scenario, LANGUAGES[lang]] = np.stack([pvals[name] for name in METHODS])
    return result, np.stack([layouts[name].ok[:count] for name in METHODS])


def verify():
    """Disjoint synthetic checks against public functions before XQuAD encoding."""
    rs = rng(99114)
    article = 5
    x = rs.standard_normal((N, 24))
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    g = keys(article, x.shape[-1], 2)
    count = len(g) // 2
    lengths = rs.integers(1, 21, size=N)
    worst = anchors = slots = 0.
    rank_checks = 0
    for row in (x.copy(), x.copy()):
        if rank_checks:
            row[2] = row[1]
        layouts = orders_for(row, g)
        for key_idx, key in enumerate(g):
            for name, (geometry, shape) in H8.items():
                direct = fractional.mark(row, key[:K], geometry=geometry, shape=shape)
                assert layouts[name].ok[key_idx] == (direct is not None)
                if direct is not None:
                    assert np.array_equal(direct, layouts[name].order[key_idx])
            for name, profile in H5.items():
                direct = assignment.assign_items(row, smooth_root(N, profile) @ key)
                assert layouts[name].ok[key_idx] == (direct is not None)
                if direct is not None:
                    assert np.array_equal(direct, layouts[name].order[key_idx])
            for name in ("white_rank", "raw_rank"):
                direct = semantic.watermark_order(row, key[0], whiten=name == "white_rank")
                assert np.array_equal(direct, layouts[name].order[key_idx])
        for scenario in SCENARIOS:
            retained, views = arrangements(article, lengths, layouts, scenario)
            y = row[retained]
            mcseed = (91085, article, 0, len(y))
            pvals = read_all(y, g[:count], views, mcseed)
            reference_draws = projection_controls(y, mcseed)
            i, j = np.triu_indices(len(y), k=1)
            raw = g[:count, 0] @ (y - y.mean(axis=0)).T
            inv, _, _ = ranks(raw, views["raw_rank"])
            for view in range(len(VIEWS)):
                for b, key in enumerate(g[:count]):
                    for name, (geometry, shape) in H8.items():
                        order = views[name][view, b]
                        obj = fractional.detect(y[order], key[:K], geometry=geometry, shape=shape)
                        z = zfrac(y, g[:count], views[name], geometry, shape)[view, b]
                        if obj.abstained:
                            assert np.isnan(z)
                        else:
                            anchors = max(anchors, abs(float(z - obj.z)))
                            worst = max(worst, abs(float(pvals[name][view, b] - obj.pvalue)))
                    for name, profile in H5.items():
                        order = views[name][view, b]
                        table = assignment.slot_scores(y[order], smooth_root(N, profile) @ key)
                        val = pvals[name][view, b]
                        if table is None:
                            assert np.isnan(val)
                        else:
                            a = assignment.slot_scores(y, key) @ smooth_root(N, profile)
                            slots = max(slots, float(np.max(np.abs(table - a[order]))))
                            expected = assignment.calibrated_pvalue(
                                smooth_log(table, profile), reference(len(y), N, profile),
                            )
                            assert expected == val
                    for name in ("white_rank", "raw_naive"):
                        order = views[name][view, b]
                        obj = semantic.detect_order(y[order], key[0], whiten=name == "white_rank")
                        if obj.valid:
                            assert pvals[name][view, b] == obj.pvalue
                            if name == "raw_naive":
                                assert inv[view, b] == obj.inversions
                                projected = reference_draws[:, order]
                                ref = (projected[:, i] > projected[:, j]).sum(axis=1)
                                p = (1 + (ref <= obj.inversions).sum()) / (1 + len(ref))
                                assert p == pvals["raw_rank"][view, b]
                                rank_checks += 1
                        else:
                            assert np.isnan(pvals[name][view, b])
                    direct = semantic.positional_z(y[views["raw_trend"][view, b]], key[0])
                    worst = max(worst, abs(float(ndtr(-direct) - pvals["raw_trend"][view, b])))
    assert rank_checks and max(worst, anchors, slots) <= 1e-8
    return {"rng": 99114, "rank_mc_checks": rank_checks,
            "max_abs_errors": {"pvalue": worst, "H8_z": anchors, "H5_matrix": slots}}


def summarize(score, ids, ok):
    """Average over keys per article first. The article is the bootstrap unit."""
    rows = []
    draws = np.random.default_rng(91086).integers(len(ids), size=(5000, len(ids)))
    weights = np.stack([np.bincount(d, minlength=len(ids)) for d in draws]) / len(ids)
    groups = {str(seed): slice(j, j + 1) for j, seed in enumerate(FIXED)}
    groups["random"] = slice(len(FIXED), None)
    for (scenario, lang), result in score.items():
        assert result.shape == (len(ids), len(METHODS), len(VIEWS), len(FIXED) + RANDOM)
        for group, mask in groups.items():
            vals = result[..., mask]
            valid = np.isfinite(vals)
            observed = np.where(valid, vals, 1)
            assert np.min(observed) >= 0 and np.max(observed) <= 1
            for alpha in ALPHAS:
                hits = observed <= alpha
                averages = hits.mean(axis=-1)
                boot = weights @ averages.reshape(len(ids), -1)
                intervals = np.quantile(boot, [.025, .975], axis=0).reshape(2, len(METHODS), -1)
                for j, method in enumerate(METHODS):
                    row = dict(lang=lang, scenario=scenario, method=method, keys=group,
                               alpha=alpha, articles=len(ids), keys_per_article=vals.shape[-1],
                               n=len(ids)*vals.shape[-1], embed_fail=int((~ok[:, j, mask]).sum()))
                    for t, name in enumerate(VIEWS):
                        actual = hits[:, j, t]
                        low, high = intervals[:, j, t]
                        row[name + "_k"] = int(actual.sum())
                        row[name + "_rate"] = float(actual.mean())
                        row[name + "_article_lo"] = float(low)
                        row[name + "_article_hi"] = float(high)
                        row[name + "_skip"] = int((~valid[:, j, t]).sum())
                    rows.append(row)
    result = score["delete", "ru"][..., len(FIXED):]
    success = (result <= .01).mean(axis=-1)
    u = success[:, METHODS.index("U_linear6")]
    comparisons = {}
    for j, method in enumerate(METHODS):
        if method != "U_linear6":
            comparisons[method] = paired_delta(u[:, 0], success[:, j, 0], ids, seed=91086)
    delta = comparisons["U_step6"]
    means = dict(zip(VIEWS, u.mean(axis=0).tolist(), strict=True))
    tests = {
        "power": means["marked"] >= .45,
        "delta": delta["delta"] >= .10,
        "interval": delta["lo"] > 0,
        "shuffle": means["shuffled"] <= .05,
        "negative": max(means[label] for label in VIEWS[1:-1]) <= .02,
    }
    primary = {
        "language": "ru", "scenario": "delete", "method": "U_linear6", "alpha": .01,
        "keys_per_article": RANDOM, "articles": len(ids), "rates": means,
        "paired_delta_vs": comparisons, "requirements": tests, "passed": all(tests.values()),
        "by_article": [
            {"article": int(article), **{name: float(score[0]) for name, score
                                        in zip(METHODS, per_article, strict=True)}}
            for article, per_article in zip(ids, success, strict=True)
        ],
    }
    return rows, primary


def run(root, model, output, checks):
    vectors, lengths, report = embeddings(root, model)
    if not report["cpu_ms_per_list_from_new_encodings"] and (root / "manifest.json").exists():
        prev = json.loads((root / "manifest.json").read_text())
        if prev["embedding_sha256"] != report["embedding_sha256"]:
            raise ValueError("the cache was modified after encoding")
        report["cpu_ms_per_list_from_new_encodings"] = prev["cpu_ms_per_list_from_new_encodings"]
    ids = list(vectors)
    ok, partial = [], {}
    start = process_time()
    for article in ids:
        x = vectors[article]
        x = x / np.linalg.norm(x, axis=2, keepdims=True)
        result, active = article_results(article, x, lengths[article])
        for condition, row in result.items():
            partial.setdefault(condition, []).append(row)
        ok.append(active)
        print("article", article, "scored", round(process_time() - start, 2), "CPU s", flush=True)
    total = process_time() - start
    score = {k: np.stack(v) for k, v in partial.items()}
    active = np.stack(ok)
    np.savez_compressed(root / "pvalues.npz", ok=active, ids=ids,
                        **{scenario+"__"+lang: arr for (scenario, lang), arr in score.items()})
    rows, primary = summarize(score, ids, active)
    report.update({"checks": checks, "primary": primary, "score_cpu_seconds": total})
    output.mkdir(exist_ok=True, parents=True)
    with (output / "xquad.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: format(v, ".12g") if isinstance(v, float) else v for k, v in row.items()})
    (output / "xquad.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print("rates", primary["rates"], "requirements", primary["requirements"], flush=True)
    print("paired", primary["paired_delta_vs"]["U_step6"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--output", type=Path, default=Path(__file__).parent / "results")
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    checks = verify()
    print(checks, flush=True)
    if not args.verify_only:
        if args.root is None or args.model is None:
            parser.error("need --root and --model")
        run(args.root, args.model, args.output, checks)
