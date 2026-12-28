"""Frozen H5c controls. Run with python -m research.semantic.controls_external.

Uses the external repositories pinned in research/semantic/README.md. Scores
are saved to a directory separate from the original H5c score cache.
"""
from __future__ import annotations

import argparse
from functools import lru_cache
from itertools import combinations, permutations
import json
from pathlib import Path
from time import process_time_ns

import numpy as np
from semfield.semfield import (
    anchored_field_statistic, block_positions, field_statistic,
    keyed_gaussian, local_position_variance,
)

from research.assignment import heldout
from research.assignment.batch import SKIP, gather, normalized
from research.assignment.design import Attack, attacks, digest
from wassermark.assignment import slot_key
from wassermark.dispersion import analytic_pvalue
from scipy.special import ndtr
from .controls import (
    BestTransitions, assign, assignment_score, first_match, lsh, semstamp,
    transition_table,
)

N = 12
SEED = 2027
FIELD_KEY = str(SEED).encode("ascii")
HALF = 1200
BLOCKS = 3
METHODS = (
    "semstamp_first", "semstamp_optimal", "semfield_global",
    "semfield_blocks3", "trait_pos", "assign",
)


def indices(total_lists):
    """Select the agreed prefixes *after* full H5c partitioning."""
    if total_lists % 2 or total_lists < 2 * HALF:
        raise ValueError("need paired calibration/test halves of 1200 or more")
    first = np.arange(HALF)
    return np.concatenate([first, first + total_lists // 2])


def plans_for(lang, total_lists):
    keep = indices(total_lists)
    return {
        label: Attack(plan.keep[keep], plan.positions[keep])
        for label, plan in attacks(lang, N, total_lists).items()
        if label in ("none", "delete", "swap")
    }


@lru_cache(maxsize=2)
def partitions(n):
    """Lexicographic (I1,I2,I3) partition enumeration as subset indices."""
    if n not in (6, 12):
        raise ValueError("the protocol uses 12 rows, and 6 for synthetic checks")
    size = n // BLOCKS
    subsets = list(combinations(range(n), size))
    ids = {s: i for i, s in enumerate(subsets)}
    out = []
    for i, first in enumerate(subsets):
        remaining = [j for j in range(n) if j not in first]
        for second in combinations(remaining, size):
            third = tuple(j for j in remaining if j not in second)
            out.append((i, ids[second], ids[third]))
    return np.asarray(subsets), np.asarray(out).T.copy()


@lru_cache(maxsize=4)
def field_directions(d):
    return np.stack([keyed_gaussian(FIELD_KEY, d, channel=i) for i in range(4)])


def block_order(x):
    """Maximize SemField's normalized anchored z at rho=0 exactly."""
    n, d = x.shape
    subsets, (a, b, c) = partitions(n)
    # Derive all aggregate squared norms from the small item Gram matrix.
    # This avoids creating [495,4,384] per document.
    gram = x @ x.T
    squares = gram[subsets[:, :, None], subsets[:, None, :]].sum(axis=(1, 2))
    products = x @ field_directions(d)[1:].T
    scores = products[subsets].sum(axis=1)
    numerator = scores[a, 0] + scores[b, 1] + scores[c, 2]
    variance = squares[a] + squares[b] + squares[c]
    live = variance > 1e-15
    z = np.full_like(numerator, SKIP)
    z[live] = numerator[live] / np.sqrt(variance[live])
    best = z.argmax()
    if z[best] == SKIP:
        return np.arange(n), SKIP
    order = subsets[[a[best], b[best], c[best]]].ravel()
    return order, float(z[best])


def block_score(x):
    n, d = x.shape
    positions = block_positions(n, BLOCKS)
    variance = local_position_variance(x, positions)
    if variance <= 1e-15:
        return SKIP
    weights = field_directions(d)[1:][positions]
    return float((weights * x).sum() / np.sqrt(variance))


def trait_order(x, directions):
    """Maximize either sign of TraitMark's positional score under permutations."""
    pos, neg = assign(x, directions), assign(x, -directions)
    u = directions[:len(x)]
    return pos if (x[pos] * u).sum() >= -(x[neg] * u).sum() else neg


def trait_score(x, directions):
    denom = np.sqrt((x * x).sum() / x.shape[-1])
    if denom <= 1e-15:
        return SKIP
    return float(abs((x * directions[:len(x)]).sum()) / denom)


def check_order(order, base):
    if not np.array_equal(np.sort(order, axis=1), np.sort(base, axis=1)):
        raise ArithmeticError("the marked and original lists differ in content")


class External:
    def __init__(self, d):
        self.raw = slot_key(SEED, N, d)
        self.unit = self.raw / np.linalg.norm(self.raw, axis=1, keepdims=True)
        self.planes = semstamp.build_lsh_hyperplanes(3, d, seed=SEED)
        self.table = transition_table()
        self.transitions = BestTransitions(self.table, max_length=N)
        self.global_key = field_directions(d)[0]
        self.errors = dict(global_max=0.0, local_max=0.0)
        self.elapsed = dict(embed_ns=0, embed_count=0, read_ns=0, read_count=0)

    def permutations(self, x):
        codes, margins = lsh(x, self.planes)
        orders = {
            "semstamp_first": np.stack([
                first_match(c, m, self.table) for c, m in zip(codes, margins, strict=True)
            ]),
            "semstamp_optimal": self.transitions.orders(codes),
            "trait_pos": np.stack([trait_order(row, self.unit) for row in x]),
            "assign": np.stack([assign(row, self.raw) for row in x]),
        }
        start = process_time_ns()
        results = [block_order(row) for row in x]
        self.elapsed["embed_ns"] += process_time_ns() - start
        self.elapsed["embed_count"] += len(x)
        chosen = np.stack([order for order, _ in results])
        orders["semfield_blocks3"] = chosen
        orders["semfield_global"] = chosen
        for perm in orders.values():
            check_order(perm, np.broadcast_to(np.arange(N), x.shape[:2]))
        return orders, np.array([z != SKIP for _, z in results])

    def original(self, row, name):
        if name == "semfield_global":
            obj = field_statistic(row, self.global_key)
            return obj.z_score if obj.null_variance > 1e-15 else SKIP
        if name == "semfield_blocks3":
            return block_score(row)
        if name == "trait_pos":
            return trait_score(row, self.unit)
        if name == "assign":
            if np.linalg.norm(row - row.mean(axis=0)) <= 1.e-12:
                return SKIP
            return assignment_score(row, self.raw)
        raise ValueError(name)

    def score(self, items, codes, order, name):
        if name.startswith("semstamp"):
            p = gather(codes, order)
            return self.table[p[:, :-1], p[:, 1:]].sum(axis=1).astype(float)
        start = process_time_ns()
        result = np.array([
            self.original(row[perm], name) for row, perm in zip(items, order, strict=True)
        ])
        if name == "semfield_blocks3":
            self.elapsed["read_ns"] += process_time_ns() - start
            self.elapsed["read_count"] += len(items)
        return result

    def evaluate(self, x, y, plans):
        source, ok_a = normalized(x)
        target, ok_b = normalized(y)
        if source.shape != target.shape or not (ok_a & ok_b).all():
            raise ValueError("need paired, finite, nonzero rows")
        orders, block_ok = self.permutations(source)
        base = np.broadcast_to(np.arange(N), source.shape[:2])
        for label, items in (("en", source), ("trans", target)):
            codes, _ = lsh(items, self.planes)
            for attack, plan in plans.items():
                scenario = label if attack == "none" else label + "_" + attack
                neg = plan.apply(base)
                out = {}
                for name in METHODS:
                    pos = plan.apply(orders[name])
                    check_order(pos, neg)
                    z0 = self.score(items, codes, neg, name)
                    z1 = self.score(items, codes, pos, name)
                    if name == "semfield_global":
                        err = float(np.max(np.abs(z1 - z0)))
                        self.errors["global_max"] = max(self.errors["global_max"], err)
                        if err > 1.e-10:
                            raise ArithmeticError("global SemField changed under permutation")
                        z1 = z0.copy()
                    if name == "semfield_blocks3":
                        z1[~block_ok] = SKIP
                        # Independently validate every batch with upstream code.
                        for order, scores in ((neg, z0), (pos, z1)):
                            reference = anchored_field_statistic(
                                items[0, order[0]], FIELD_KEY, rho=0.0,
                                positions=block_positions(order.shape[1], BLOCKS),
                            )
                            expected = reference.z_score if reference.null_variance > 1.e-15 else SKIP
                            if scores[0] != SKIP:
                                err = abs(float(scores[0] - expected))
                                self.errors["local_max"] = max(self.errors["local_max"], err)
                                if err > 1.e-10:
                                    raise ArithmeticError("block detector disagrees with SemField")
                    out[name] = np.column_stack([z0, z1])
                yield scenario, out

    def cpu_report(self):
        return {
            k + "_mean_cpu_ms": self.elapsed[k + "_ns"] / self.elapsed[k + "_count"] / 1e6
            for k in ("embed", "read")
        }


def verify():
    """Numerical and split checks without any H5c vectors."""
    rng = np.random.default_rng(41303)
    base = np.arange(N)
    for lang, count in (("rus", 12000), ("qqp", 3000)):
        idx = indices(count)
        assert np.array_equal(idx[:HALF], np.arange(HALF))
        assert np.array_equal(idx[HALF:], np.arange(HALF) + count // 2)
        full = attacks(lang, N, count)
        limited = plans_for(lang, count)
        perm = rng.permuted(np.broadcast_to(base, (count, N)), axis=1)
        for tag, plan in limited.items():
            assert np.array_equal(plan.apply(perm[idx]), full[tag].apply(perm)[idx])
            check_order(plan.apply(perm[idx]), plan.apply(np.broadcast_to(base, (len(idx), N))))

    ctrl = External(384)
    subsets, split = partitions(12)
    assert subsets.shape == (495, 4) and split.shape == (3, 34650)
    assert len(np.unique(split.T, axis=0)) == 34650
    assert np.all(np.sort(subsets[split.T].reshape(-1, 12), axis=1) == base)
    perm = np.array(list(permutations(range(6))))
    for _ in range(3):
        x = normalized(rng.standard_normal((1, 6, 384)))[0][0]
        order, best = block_order(x)
        assert abs(best - block_score(x[order])) < 1e-10
        reference = [
            anchored_field_statistic(
                x[p], FIELD_KEY, rho=0.0, positions=block_positions(6, BLOCKS),
            ).z_score for p in perm
        ]
        assert abs(best - max(reference)) < 1e-10
        picked = trait_order(x, ctrl.unit)
        val = trait_score(x[picked], ctrl.unit)
        assert abs(max(trait_score(x[p], ctrl.unit) for p in perm) - val) < 1e-10
        p = analytic_pvalue(x[picked], ctrl.unit[:6], "trait_pos")
        assert abs(2 * ndtr(-val) - p) < 1e-10

    x, y = rng.normal(size=(2, 32, N, 384))
    x, y = normalized(x)[0], normalized(y)[0]
    plan = {t: a for t, a in attacks("rus", N, len(x)).items() if t != "shuffle"}
    scores = dict(ctrl.evaluate(x, y, plan))
    assert set(scores) == {"en", "en_delete", "en_swap", "trans", "trans_delete", "trans_swap"}
    for rows in scores.values():
        assert set(rows) == set(METHODS)
        for row in rows.values():
            assert row.shape == (len(x), 2) and np.isfinite(row).all()
        assert np.array_equal(rows["semfield_global"][:, 0], rows["semfield_global"][:, 1])
    for name in METHODS:
        a, b = scores["en"][name].T
        if name != "semstamp_first":
            assert np.all(b + 1e-10 >= a)
    assert np.all(scores["en"]["semstamp_optimal"][:, 1] >= scores["en"]["semstamp_first"][:, 1])
    for i, row in enumerate(x):
        order, expected = block_order(row)
        assert abs(scores["en"]["semfield_blocks3"][i, 1] - expected) < 1e-10
    return {
        "seed": 41303, "n": N, "dim": 384, "synthetic_lists": len(x),
        "partition_count": split.shape[1], "small_brute_permutations": len(perm),
        "errors": ctrl.errors, "semfield_blocks3": ctrl.cpu_report(),
    }


def run(cache, raw, lang, batch):
    if batch < 1:
        raise ValueError("batch must be positive")
    path = raw / f"{lang}-{N}-{SEED}.npz"
    raw.mkdir(parents=True, exist_ok=True)
    if path.exists():
        existing = heldout.load_scores(path)
        if set(existing["en"]) != set(METHODS):
            raise FileExistsError("use a separate directory for the external controls")
    data, checksum = heldout.read(cache, lang)
    count = len(data) // N
    select = indices(count)
    plans = plans_for(lang, count)
    rows = data.reshape(count, N, 2, -1)[select]
    del data
    ctrl = External(rows.shape[-1])
    scores = {}
    for start in range(0, len(rows), batch):
        region = slice(start, min(start + batch, len(rows)))
        part = {k: Attack(a.keep[region], a.positions[region]) for k, a in plans.items()}
        for name, result in ctrl.evaluate(rows[region, :, 0], rows[region, :, 1], part):
            target = scores.setdefault(name, {})
            for method, values in result.items():
                if method not in target:
                    target[method] = np.full((len(rows), 2), np.nan)
                target[method][region] = values
        print(lang, region.stop, "/", len(rows), flush=True)
    if any(not np.isfinite(z).all() for rows in scores.values() for z in rows.values()):
        raise ArithmeticError("missing scores")
    heldout.save_scores(raw, lang, N, SEED, scores)
    record = {
        "lang": lang, "seed": SEED, "n": N, "full_lists": count, "per_half": HALF,
        "indices_sha256": digest(select), "embeddings_sha256": checksum,
        "errors": ctrl.errors, "semfield_blocks3": ctrl.cpu_report(),
    }
    path.with_suffix(".json").write_text(json.dumps(record, indent=2) + "\n")
    print(record)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path, nargs="?")
    parser.add_argument("raw", type=Path, nargs="?")
    parser.add_argument("--languages", choices=("rus", "qqp"), nargs="+", default=["rus", "qqp"])
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    print(json.dumps(verify(), indent=2), flush=True)
    if not args.verify_only:
        if args.raw is None or args.cache is None:
            parser.error("supply CACHE and RAW, or use --verify-only")
        for lang in args.languages:
            run(args.cache, args.raw, lang, args.batch)
