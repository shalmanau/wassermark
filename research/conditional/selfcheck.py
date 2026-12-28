"""Synthetic preflight for H10c. Does not read a corpus."""

import numpy as np
from scipy.special import ndtr

from research.assignment.batch import SKIP
from research.assignment.design import attacks, lang_id
from research.fractional.batch import evaluate_batch
from wassermark.assignment import slot_key
from wassermark.conditional import prepare
from wassermark.fractional import mark
from .heldout import GEOMETRIES, KEY, N, SCENARIOS, evaluate, scenario_indices, summarize


def run(lang):
    b, d, draws = 12, 24, 999
    rng = np.random.default_rng([665507, lang_id(lang)])
    data = rng.standard_normal((b, N, 2, d))
    data[b // 2, 1, 0] = data[b // 2, 0, 0]
    data[b // 2 + 1, 0, 1] = 0.0
    data[b // 2 + 2, :, 1] = data[b // 2 + 2, 0, 1]
    x, y = data[:, :, 0], data[:, :, 1]
    plans = attacks(lang, N, b)
    reference = dict(evaluate_batch(x, y, KEY, plans))
    p, skips, unmarked = evaluate(data.reshape(-1, 2, d), lang, draws=draws, log_every=0)
    key = slot_key(KEY, 6, d)
    for g, geometry in enumerate(GEOMETRIES):
        for j, scenario in enumerate(SCENARIOS):
            target = reference[scenario][geometry + "_linear6"][b // 2:, ::-1]
            np.testing.assert_array_equal(skips[g, j, :, :2], target == SKIP)
            np.testing.assert_allclose(p[g, j, :, 0, :2], ndtr(-target), atol=1e-10)
            plan = plans[scenario.partition("_")[2] or "none"]
            base = np.broadcast_to(np.arange(N), (b, N)).copy()
            field = int(scenario.startswith("trans"))
            for k, i in enumerate(range(b // 2, b)):
                chosen = mark(x[i], key, geometry=geometry)
                assert unmarked[g, k] == (chosen is None)
                ids, positive, file = scenario_indices(plan, i, chosen)
                np.testing.assert_array_equal(ids[file], plan.apply(base)[i])
                if chosen is not None:
                    reordered = base.copy()
                    reordered[i] = chosen
                    np.testing.assert_array_equal(ids[positive], plan.apply(reordered)[i])
                uniform = np.random.default_rng([665506, lang_id(lang), i, j]).permutation(len(ids))
                for t, order in enumerate((positive, file, uniform)):
                    if order is None:
                        assert (p[g, j, k, :, t] == 1).all()
                        continue
                    table = prepare(data[i, ids[order], field], key, geometry=geometry)
                    if table is None or not np.isfinite(table.score()):
                        assert skips[g, j, k, t]
                        assert (p[g, j, k, :, t] == 1).all()
                        continue
                    rank = table.monte_carlo(seed=[665505, lang_id(lang), i, j], draws=draws)
                    assert rank.pvalue == p[g, j, k, 2, t]
                    assert table.gaussian_p() == p[g, j, k, 1, t]
    summary, primary = summarize(lang, p, skips, unmarked, boot=20)
    assert (primary is None) == (lang != "rus")
    assert summary["U"]["mark_abstain"] == 1
    assert summary["R"]["mark_abstain"] == 0
    print(lang, "preflight passed", flush=True)


if __name__ == "__main__":
    for lab in ("rus", "qqp"):
        run(lab)
