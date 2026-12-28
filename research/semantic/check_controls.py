"""Small signed-off checks for external controls. See README for PYTHONPATH."""

from itertools import permutations

import numpy as np

from controls import BestTransitions, Controls, assign, transition_table
from evaluate import compare, conditions, edit_orders, groups
from wassermark.semantic import detect_order, watermark_order


def verify():
    rng = np.random.default_rng(7441)
    table = transition_table()
    assert np.array_equal(table.sum(axis=1), np.full(8, 2))
    dp = BestTransitions(table, max_length=7)
    for n in range(2, 8):
        codes = rng.integers(8, size=(10, n))
        best = dp.orders(codes)
        perms = np.array(list(permutations(range(n))))
        for cells, chosen in zip(codes, best, strict=True):
            brute = cells[perms]
            optimum = table[brute[:, :-1], brute[:, 1:]].sum(axis=1).max()
            c = cells[chosen]
            assert table[c[:-1], c[1:]].sum() == optimum
        x = rng.standard_normal((n, 64))
        g = rng.standard_normal((n, 64))
        chosen = assign(x, g)
        assert np.isclose(np.sum(x[chosen] * g), np.sum(x[perms] * g, axis=(1, 2)).max())

    batch = rng.standard_normal((20, 7, 64)).astype(np.float32)
    batch /= np.linalg.norm(batch, axis=-1, keepdims=True)
    controls = Controls(2027, 64, dp)
    orders = controls.permutations(batch)
    marked, _ = controls.score(batch, orders)
    null_orders = {k: np.tile(np.arange(7), (20, 1)) for k in orders}
    null, _ = controls.score(batch, null_orders)
    assert np.allclose(marked["field"][0], null["field"][0], atol=1e-10)
    assert (marked["assign"][0] >= null["assign"][0] - 1e-9).all()
    assert (marked["optimal"][0] >= marked["first"][0]).all()
    for i, x in enumerate(batch):
        for name in ("whiten", "raw"):
            white = name == "whiten"
            idx = watermark_order(x, controls.g, whiten=white)
            assert np.array_equal(idx, orders[name][i])
            assert detect_order(x, controls.g, whiten=white).pvalue == null[name][1][i]
            assert detect_order(x[idx], controls.g, whiten=white).inversions == 0
            assert marked[name][0][i] == 0
    # Test the source split with deliberately incomplete boundary blocks.
    x = groups(np.arange(109)[:, None], 12, 49)
    assert x.shape == (9, 12, 1)
    assert 48 not in x and x[4, 0, 0] == 49
    source_orders = {"whiten": np.stack([rng.permutation(12) for _ in range(5)])}
    for _, observed, null_order, keep in conditions({"en": x, "de": x}):
        reduced = edit_orders(source_orders, null_order, keep, 4)["whiten"]
        for j, indices in enumerate(reduced):
            sorted_rows = observed[4 + j, indices, 0]
            assert np.array_equal(np.sort(sorted_rows), observed[4 + j, :, 0])
            if keep is not None:
                source = x[4 + j, source_orders["whiten"][j], 0]
                assert np.array_equal(source[np.isin(source, sorted_rows)], sorted_rows)
    # Strict calibration includes ties and cannot resolve 0.1% with 100 rows.
    vals = np.arange(102, dtype=float)
    vals[100:] = [99, 101]
    null = {"first": (vals, None, np.zeros(102, dtype=bool))}
    marks = {"first": (vals[100:], None, np.zeros(2, dtype=bool))}
    output = list(compare(null, marks, 100, "en", {"first": vals[:100]}))
    assert len(output) == 1 and output[0][0]["alpha"] == 0.01
    assert output[0][1].tolist() == output[0][2].tolist() == [False, True]
    print("Assignment, transition DP, ranks, invariance, split and edit checks passed.")


if __name__ == "__main__":
    verify()
