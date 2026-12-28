"""H5c synthetic audit. Does not read the real split, its IDs, or its results."""

from __future__ import annotations

import argparse
import bz2
from contextlib import redirect_stdout
from fractions import Fraction
import io
from itertools import combinations, permutations
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.special import logsumexp

from research.assignment import analysis, batch, design, prepare
from wassermark.assignment import assign_items, slot_scores
from wassermark.semantic import inversion_pvalue
from wassermark.smooth import smooth_key, smooth_log, smooth_root


def _tsv(path, entries):
    with bz2.open(path, "wt", encoding="utf-8") as file:
        for row in entries:
            file.write("\t".join(map(str, row)) + "\n")


def _fake_corpora(root):
    """Six groups of 96 cross-linked sources plus ineligible rows."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    taco, qqp = root / "tatoeba", root / "qqp"
    taco.mkdir(parents=True)
    qqp.mkdir()
    eng = {}
    origins = {}
    repeated = None
    for lang_index, lang in enumerate(("bel", "rus", "deu", "fra", "eng"), 1):
        tgt = eng if lang == "eng" else {}
        edges = []
        for group in range(96):
            number = lang_index * 100000 + group * 10
            for source in (number, number + 1):
                eng[source] = f"The source numbered {source} has enough words here"
                edges.append((source, number + 2))
                origins[lang, source] = group
            tgt[number + 2] = f"Translated item for group {number}"
            edges.append(edges[-1])
        first = lang_index * 100000
        # A bridge from a previous language must be rejected globally.
        if lang_index > 1:
            tgt[first + 3000] = f"Already selected in group {first - 100000}"
            edges.append((first - 100000, first + 3000))
        # Filter checks, respectively length, URL, and normalized repetition.
        eng[first + 4000] = "Too few words"
        eng[first + 4001] = "A banned example with a URL https://example.invalid"
        eng[first + 4002] = "Here are enough words but both sides coincide"
        for offset in range(3):
            s, t = first + 4000 + offset, first + 5000 + offset
            tgt[t] = eng[s].upper() if offset == 2 else f"Other candidate number {t}"
            edges.append((s, t))
        _tsv(taco / f"eng-{lang}_links.tsv.bz2", edges)
        if lang != "eng":
            _tsv(taco / f"{lang}_sentences.tsv.bz2", ((i, lang, t) for i, t in tgt.items()))
        else:
            repeated = tgt[first + 2].upper() + "!"
    _tsv(taco / "eng_sentences.tsv.bz2", ((i, "eng", t) for i, t in eng.items()))

    pairs = []
    for group in range(96):
        b = f"Which item belongs to class {group}?"
        rows = [
            (f"How can we locate sample class {group}?", b, 1),
            (f"Where is the specified sample class {group}?", b.upper() + "!", 1),
            (b, f"Which item belongs to class {(group + 1) % 96}?", 0),
        ]
        for x, y, label in rows:
            i = len(pairs)
            if label:
                origins["qqp", i] = group
            pairs.append({"idx": i, "question1": x, "question2": y, "label": label})
    pairs.append({
        "idx": len(pairs), "label": 1, "question1": repeated,
        "question2": "A new partner for an existing Tatoeba row",
    })
    pq.write_table(pa.Table.from_pylist(pairs), qqp / "train.parquet")
    return origins


def check_selection():
    with TemporaryDirectory() as work, redirect_stdout(io.StringIO()):
        root = Path(work)
        dest, ids, replay = root / "rows", root / "ids", root / "replay"
        origins = _fake_corpora(root)
        prepare.select(root, dest, ids)
        prepare.replay(root, replay, ids)
        sources = set()
        totals = {}
        for lang in ("bel", "rus", "deu", "fra", "eng", "qqp"):
            path = dest / f"{lang}.jsonl"
            assert path.read_bytes() == (replay / path.name).read_bytes()
            rows = [json.loads(line) for line in path.read_text().splitlines()]
            assert len(rows) == 96
            assert {origins[lang, s] for s, _, _, _ in rows} == set(range(96))
            for _, _, x, y in rows:
                for t in (x, y):
                    name = prepare.norm(t)
                    assert name not in sources
                    sources.add(name)
            totals[lang] = len(rows)
        # The single edited file is synthetic and lives only in the temporary directory.
        folder = root / "tatoeba"
        text = prepare.sentences(folder, "eng")
        first = json.loads((dest / "bel.jsonl").read_text().splitlines()[0])
        text[first[0]] += " edited"
        _tsv(folder / "eng_sentences.tsv.bz2", ((i, "eng", t) for i, t in text.items()))
        try:
            prepare.replay(root, replay, ids)
        except ValueError as exc:
            assert "changed/removed" in str(exc)
        else:
            raise AssertionError("replay failed to detect a changed sentence")
        return {
            "synthetic_pairs": totals, "distinct_normalized_strings": len(sources),
            "replay_exact": True, "mutation_rejected": True,
        }


def check_graph():
    t = 0.25
    for _ in range(12):
        t -= (t - (1 - t) ** 4) / (1 + 4 * (1 - t) ** 3)
    return {"size4_first_half_unshuffled": 1 - t, "size4_last_half_unshuffled": t}


def check_design():
    count = 96 * 5
    expected = np.random.default_rng([116903, int.from_bytes(b"syn", "big")]).permutation(count)
    order = design.row_order("syn", count)
    np.testing.assert_array_equal(order, expected)
    np.testing.assert_array_equal(order, design.row_order("syn", count))
    assert not np.array_equal(order, design.row_order("oth", count))
    rng = np.random.default_rng(5358)
    checked = 0
    for n in (8, 12, 16):
        labels = order.reshape(-1, n)
        assert set(labels[:len(labels) // 2].ravel()).isdisjoint(labels[len(labels) // 2:].ravel())
        assert set(labels[:len(labels) // 2].ravel()) == set(order[:count // 2])
        masks = design.attacks("syn", n, count // n)
        base = np.tile(np.arange(n), (len(labels), 1))
        marked = np.array([rng.permutation(n) for _ in labels])
        assert set(masks) == {"none", "shuffle", "delete", "swap"}
        for kind, attack in masks.items():
            observed = attack.apply(marked)
            control = attack.apply(base)
            np.testing.assert_array_equal(np.sort(observed, axis=1), np.sort(control, axis=1))
            for p, q, actual in zip(marked, control, observed, strict=True):
                if kind == "delete":
                    assert len(q) == n - n // 4
                    assert actual.tolist() == [i for i in p if i in q]
                else:
                    np.testing.assert_array_equal(np.sort(q), np.arange(n))
                    np.testing.assert_array_equal(actual, p[q])
                if kind == "swap":
                    diff = abs(q - np.arange(n))
                    assert (diff <= 1).all() and np.count_nonzero(diff) == 2 * (n // 4)
                    np.testing.assert_array_equal(q[q], np.arange(n))
                if kind == "none":
                    np.testing.assert_array_equal(actual, p)
                checked += 1
    # Recompute only the anonymous index/mask digests from the published
    # planned sizes. Never open corpus ID files, embeddings or scores.
    planned = {"bel": 4800, "rus": 144000, "deu": 28800, "fra": 28800, "eng": 24000, "qqp": 36000}
    hashed = json.loads((Path(__file__).parents[1] / "assignment" / "partitions.json").read_text())
    assert {lang: design.manifest(lang, size) for lang, size in planned.items()} == hashed
    return {
        "synthetic_pairs": count, "paired_attacks_checked": checked,
        "planned_digest_groups_matched": len(planned),
    }


def check_optimal():
    cases = 0
    valid = 0
    for m, n in ((2, 2), (2, 3), (3, 3)):
        labels = np.arange(3 ** (m * n))
        tables = labels[:, None] // (3 ** np.arange(m * n)) % 3 - 1
        tables = tables.reshape(len(labels), m, n)
        cols, ok = batch.optimal(tables)
        candidates = np.stack([
            tables[:, np.arange(m), perm].sum(axis=1)
            for perm in permutations(range(n), m)
        ], axis=1)
        best = candidates.max(axis=1)
        expected = (candidates == best[:, None]).sum(axis=1) == 1
        got = np.take_along_axis(tables, cols[:, :, None], axis=2).sum(axis=(1, 2))
        np.testing.assert_array_equal(got, best)
        np.testing.assert_array_equal(ok, expected)
        cases += len(tables)
        valid += int(ok.sum())
    # A true readout tie permits direct scoring but not a unique assignment.
    x = np.eye(8, 11)[None, :, :]
    key = np.repeat(np.arange(11)[None, :], 8, axis=0).astype(float)
    feat = batch.project(x, key)
    observed = batch.score(feat, batch.embed(feat))
    for method in ("W", "R"):
        assert observed[method + "_dp"][0] != batch.SKIP
        assert observed[method + "_diag"][0] != batch.SKIP
        assert observed[method + "_refit"][0] == batch.SKIP
    return {"ternary_tables": cases, "unique": valid, "ties": cases - valid}


def check_statistics():
    for alpha, n in ((0.01, 99), (0.001, 999)):
        for size in (n - 1, n):
            x = np.zeros((2 * size, 2))
            x[:size, 0] = np.arange(size)
            x[:size, 1] = 100000  # No positive may calibrate.
            x[size:, :] = size - 1  # Exact ties with the maximum.
            x[-1, 1] = size
            x[-2, 1] = batch.SKIP
            rows = list(analysis.summary_blocks({"en": {"W_diag": x}}, "syn", 12, 2027, secondary=False))
            item = next(row for row in rows if row["alpha"] == alpha)
            if size < n:
                assert item["mode"] == "insufficient"
            else:
                assert item["tp"] == 1 and item["fp"] == 0 and item["skip_pos"] == 1
                assert item["threshold_gt"] == size - 1
    # Same calibration rows, paired source outcomes and three fixed hypotheses.
    def artificial(hits):
        x = np.zeros((4000, 2))
        x[2000:2000 + hits, 1] = 1.0
        return x

    data = {
        "trans_delete": {"W_dp": artificial(1600), "W_diag": artificial(1200), "raw_trend": artificial(1800)},
        "trans": {"W_dp": artificial(1600), "raw_rank": artificial(1400)},
    }
    data["trans"]["raw_rank"][2000:2010, 0] = 1
    result = analysis.confirm(data, draws=100)
    assert result["passed"] and len(result["comparisons"]) == 3
    for row in result["comparisons"]:
        test = row["mcnemar"]
        discordant = test["a_only"] + test["b_only"]
        assert min(test["a_only"], test["b_only"]) == 0
        assert math.isclose(test["p"], 2 ** (1 - discordant), rel_tol=1e-10)
        adjustment = 3 if discordant == 400 else 2
        assert math.isclose(row["holm_p"], adjustment * test["p"], rel_tol=1e-10)
    data["trans"]["raw_rank"][2010, 0] = 1
    assert not analysis.confirm(data, draws=100)["passed"]
    return {
        "smallest_calibration_sizes_verified": [99, 999],
        "ties_are_conservative": True, "holm_three_paired_tests": True,
        "fpr_margin_10_over_2000_pass": True, "fpr_margin_11_over_2000_fail": True,
    }


def additive_oracle(u, v):
    """Factorized sum over row/slot subsets. No prefix sums or DP."""
    tau, skip = 1.5, 0.15
    m, n = len(u), len(v)
    weights = np.array([1.0, skip, skip**2])
    log_priors = np.log(weights / weights.sum())
    logs = []
    for i, log_prior in enumerate(log_priors):
        k = min(m, n) - i
        a = np.array(list(combinations(range(m), k)))
        b = np.array(list(combinations(range(n), k)))
        neighbors = np.count_nonzero(np.diff(b, axis=1) == 1, axis=1)
        variance = k - neighbors / (m - 1)
        row_sum = logsumexp(tau * u[a].sum(axis=1)) - math.log(len(a))
        col_sum = logsumexp(tau * v[b].sum(axis=1) - tau**2 * variance / 2) - math.log(len(b))
        logs.append(row_sum + col_sum + log_prior)
    return float(logsumexp(logs))


def check_smooth():
    rng = np.random.default_rng(65552)
    errors = []
    covariance_errors = []
    for m, n in ((6, 8), (9, 12), (12, 9), (12, 12), (12, 16), (16, 16)):
        sums = (np.eye(n, n + 1) + np.eye(n, n + 1, k=1)) / math.sqrt(2)
        root = smooth_root(n, "ma1")
        covariance_errors.append(float(np.max(np.abs(root @ root.T - sums @ sums.T))))
        for scale in (0.0, 1.0, 1000.0):
            u, v = rng.normal(size=m) * scale, rng.normal(size=n) * scale
            score = smooth_log(u[:, None] + v[None, :], "ma1")
            errors.append(float(abs(score - additive_oracle(u, v))))
        key = smooth_key(2027, n, 32, "ma1")
        assert slot_scores(np.ones((m, 32)), key) is None
        assert assign_items(np.ones((n, 32)), key) is None
    assert max(errors) < 1e-9 and max(covariance_errors) < 1e-12
    return {
        "cases": len(errors), "max_log_difference": max(errors),
        "max_covariance_difference": max(covariance_errors),
        "constant_input_abstention": True,
    }


def check_kendall():
    output = {}
    for m in (6, 8, 9, 12, 16):
        counts = [1]
        for i in range(1, m):
            next_counts = [0] * (len(counts) + i)
            for d, c in enumerate(counts):
                for shift in range(i + 1):
                    next_counts[d + shift] += c
            counts = next_counts
        assert sum(counts) == math.factorial(m)
        tails = [Fraction(sum(counts[:i + 1]), math.factorial(m)) for i in range(len(counts))]
        for d, f in enumerate(tails):
            assert abs(float(f) - inversion_pvalue(m, d)) < 1e-12
        for alpha in (Fraction(1, 100), Fraction(1, 1000)):
            j = next(index for index, value in enumerate(tails) if value > alpha)
            current, following = tails[j - 1] if j else Fraction(), tails[j]
            fraction = (alpha - current) / (following - current)
            assert current + fraction * (following - current) == alpha
            output[f"m={m}/alpha={float(alpha)}"] = {
                "max_D": j - 1 if j else None, "exact_level": float(current),
                "next_level": float(following), "fraction_of_next_mass": float(fraction),
            }
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = {
        "graph_example": check_graph(), "synthetic_selection": check_selection(),
        "synthetic_splits": check_design(), "optimal": check_optimal(),
        "statistics": check_statistics(),
        "ma1": check_smooth(), "uniform_order": check_kendall(),
    }
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(result["ma1"], result["synthetic_selection"])
