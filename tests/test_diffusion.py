"""The scheduler and top-k hook should be testable with no model downloads."""
from types import SimpleNamespace
import pytest

torch = pytest.importorskip("torch")

from wassermark.diffusion import sample_ar, sample_mdlm


class Tiny:
    mask_id, eos_id = 5, 4

    def __init__(self):
        self.calls = 0

    def __call__(self, x, positions):
        self.calls += 1
        assert x.gather(1, positions).eq(self.mask_id).all()
        # EOS and MASK are attractive on purpose, but must be excluded.
        return torch.tensor([0.0, 0.1, 0.2, 0.3, 5.0, 10.0]).expand(*positions.shape, 6)


class AR:
    def __call__(self, input_ids, past_key_values, use_cache):
        assert use_cache
        if past_key_values is not None:
            assert input_ids.shape[1] == 1
        scores = torch.tensor([0.0, 0.1, 0.2, 0.3, 5.0, 10.0])
        return SimpleNamespace(
            past_key_values=True, logits=scores.expand(*input_ids.shape, 6)
        )


@pytest.mark.parametrize("schedule", ["random", "confidence"])
@pytest.mark.parametrize("boundaries", [True, False])
def test_mdlm_shared_sampling(schedule, boundaries):
    x = torch.tensor([[2, 3], [3, 1]])
    opts = dict(n_tokens=9, steps=4, seed=2, top_k=4, boundaries=boundaries, schedule=schedule)
    mdlm = Tiny()
    plain = sample_mdlm(mdlm, x, **opts)
    assert mdlm.calls == 4
    assert plain.ids.shape == (2, 9)
    assert torch.all((plain.ids >= 0) & (plain.ids < 4))
    assert torch.equal(plain.kl, torch.zeros_like(plain.kl))
    assert torch.equal(plain.ids, sample_mdlm(mdlm, x, bias=torch.zeros(4), **opts).ids)
    biased = sample_mdlm(mdlm, x, bias=torch.tensor([100., 0., 0., 0.]), **opts)
    assert biased.ids.eq(0).all()
    assert torch.allclose(biased.kl, biased.base_nll, atol=1e-6)
    assert torch.equal(x, torch.tensor([[2, 3], [3, 1]]))


def test_same_distribution_and_bias_across_decoders():
    x = torch.tensor([[1], [3]])
    opts = dict(n_tokens=8, seed=7, top_k=4, bias=torch.tensor([-1., 0., 1., 0.]))
    # At equal confidence, the stable sort keeps left-to-right order.
    ar = sample_ar(AR(), x, vocab_size=4, **opts)
    dlm = sample_mdlm(Tiny(), x, steps=8, **opts)
    assert torch.equal(ar.ids, dlm.ids)
    assert torch.allclose(ar.kl, dlm.kl)
    assert torch.allclose(ar.base_nll, dlm.base_nll)


def test_invalid_schedule():
    for opts in (dict(steps=33), dict(schedule="unknown"), dict(top_k=5), dict(temperature=0)):
        with pytest.raises(ValueError):
            sample_mdlm(Tiny(), torch.tensor([[0]]), **opts)


def test_sparse_ridge_matches_dense_with_repeated_and_unknown_types():
    import numpy as np
    pytest.importorskip("tokenizers")
    pytest.importorskip("pyarrow")
    from research.diffusion.align import Ridge, matrix

    x, size, freq = matrix([["a", "a", "b"], [], ["b", "c"], ["a"]], {"a": 0, "b": 1})
    assert freq.tolist() == [3, 2]
    assert x[2, 1] == pytest.approx(1.0 / np.sqrt(2))
    projection = np.eye(4) - np.outer(size, size) / (size @ size)
    dense = projection @ x.toarray()
    y = np.array([3., 1., -1., 2.])
    expected = np.linalg.solve(dense.T @ dense + 2.4 * np.eye(2), dense.T @ y)
    model = Ridge(x, size, alpha=2.4)
    np.testing.assert_allclose(model.fit(y), expected)
    np.testing.assert_allclose(model.project(expected), dense @ expected)


def test_packed_pairs_and_kl_calibration():
    import numpy as np
    pytest.importorskip("tokenizers")
    from research.diffusion.controls import PackedPairs, Trace, calibrate

    pairs = PackedPairs(4, 17)
    dense = np.unpackbits(pairs.bits).reshape(4, 4)
    candidates = torch.arange(4).view(1, 1, 4)
    x = torch.tensor([[2, 5, 3]])
    actual = pairs(x, torch.tensor([[1]]), candidates)
    np.testing.assert_array_equal(actual.flatten().numpy(), dense[2] + dense[:, 3])
    np.testing.assert_allclose(pairs.scores([[2, 1, 3], [], [1]]),
                               [(2 * (int(dense[2, 1]) + int(dense[1, 3])) - 2) / np.sqrt(2), 0., 0.])
    assert not pairs(torch.full_like(x, 5), torch.tensor([[1]]), candidates).any()

    trace = Trace()
    trace(x, torch.tensor([[1]]), candidates, torch.zeros((1, 1, 4)))
    mark = SimpleNamespace(bias=lambda delta: torch.tensor([-1., 1., -1., 1.]) * delta)
    result = calibrate(trace, mark, target=0.12)
    assert result["reached"]
    assert result["on_clean_states"] == pytest.approx(0.12, abs=1e-6)
    mark.bias = lambda delta: torch.zeros(4)
    result = calibrate(trace, mark)
    assert not result["reached"] and result["no_choice_fraction"] == 1.


def test_checkpoint_replays_observed_states_and_refuses_changed_inputs(tmp_path):
    pytest.importorskip("transformers")
    from research.diffusion.checkpoints import Checkpoints
    from research.diffusion.controls import Trace

    store = Checkpoints(tmp_path, {"batch": 2})
    model = Tiny()
    x = torch.tensor([[1, 3], [3, 1]])

    def draw(cache):
        trace = Trace()
        sample, seconds, _ = cache.draw(
            "trace", 0, x, 101, "cpu", trace,
            lambda observe: sample_mdlm(model, x, n_tokens=4, steps=2, seed=101, top_k=4, observe=observe),
        )
        return sample, seconds, trace.steps

    sample, seconds, states = draw(store)
    cache = Checkpoints(tmp_path, {"batch": 2})
    replay, duration, restored = draw(cache)
    assert cache.hits == 1 and model.calls == 2
    assert duration == seconds and torch.equal(sample.ids, replay.ids)
    for left, right in zip(states, restored, strict=True):
        assert all(torch.equal(l, r) for l, r in zip(left, right, strict=True))
    with pytest.raises(ValueError, match="Different manifest"):
        Checkpoints(tmp_path, {"batch": 8})
    x[0, 0] = 2
    with pytest.raises(ValueError, match="Inputs changed"):
        draw(cache)


def test_report_thresholds_and_bootstrap_on_synthetic_scores():
    """Exercise all non-smoke report branches on artificial detector scores."""
    import numpy as np
    pytest.importorskip("tokenizers")
    from research.diffusion.report import METHODS, _evaluate, _pools, compare

    keys = [17, 43]
    rows = []

    def add(source, group, value, method="clean", key=0):
        rows.append(dict(source=source, group=group, en=str(value), cut=str(value), de=str(value),
                         method=method, key=key, external_nll=4., kl=.12, base_nll=3.,
                         repeat3=.1, retokenized_changed=False))

    for i in range(1000):
        add(i, "calibration", i / 1000)
    for i in range(4):
        add(1000 + i, "negative", .0)
        add(2000 + i, "paired", .0)
        for key in keys:
            for j, method in enumerate(METHODS):
                add(2000 + i, "paired", (j + 1) / 3, method, key)
    effects, reports = {}, []
    for key in keys:
        for method in METHODS:
            mark = SimpleNamespace(key=key, method=method, score=lambda texts, lang: (np.array(texts, float), 0))
            points, effects[method, key], _ = _evaluate(mark, _pools(rows, method, key), smoke=False)
            reports.extend(points)
    result = compare(keys, rows, effects, reports)
    assert len(reports) == 2 * 4 * 10
    assert result["check"]["strongest"] == "one_way" and result["check"]["effect_gate"]
    assert result["check"]["difference"]["n_sources"] == 4
    assert result["views"]["de"]["h2"]["points"][1]["fpr"] == 0.
    assert result["views"]["de"]["h2"]["points"][1]["tpr"] == 1.


def test_clean_path_derivative_matches_exact_finite_difference_when_order_reverses():
    import numpy as np
    pytest.importorskip("tokenizers")
    from research.diffusion.response import path_scores

    # Generate text position 1 first. The next distribution and its two weights
    # depend on that choice. D is an arbitrary nonlinear downstream statistic.
    completion = torch.tensor([[0, 0], [1, 0], [0, 1], [1, 1]])
    x1, x0 = completion[:, 1], completion[:, 0]
    first = torch.tensor([.2, -.4], dtype=torch.float64)
    second = torch.tensor([[-.9, .7], [.5, .1]], dtype=torch.float64)
    a = torch.tensor([-.2, .5], dtype=torch.float64)
    b = torch.tensor([[1., -1.], [-.3, .7]], dtype=torch.float64)
    candidates = torch.arange(2).expand(4, 1, 2)
    masked = torch.full_like(completion, 2)
    partial = torch.stack([x0*0+2, x1], dim=1)
    steps = [
        (masked, torch.ones((4, 1), dtype=torch.long), candidates, first.expand(4, 1, 2)),
        (partial, torch.zeros((4, 1), dtype=torch.long), candidates, second[x1, None, :]),
    ]

    def bias(state, pos, choices):
        if pos[0, 0]:
            return a.expand(4, 1, 2)
        return b[state[:, 1], None, :]

    def probabilities(delta):
        p = (first+delta*a).softmax(-1)[x1]
        q = (second+delta*b).softmax(-1)[x1, x0]
        return (p*q).numpy()

    d = np.array([.2, .6, -.5, 1.3])
    s, _, info = path_scores(completion, steps, bias)
    p0 = probabilities(0.)
    h = 1e-5
    finite = (probabilities(h)-probabilities(-h)) @ d / (2*h)
    assert p0 @ s == pytest.approx(0., abs=1e-12)
    assert p0 @ s**2 == pytest.approx(p0 @ info, abs=1e-12)
    assert p0 @ (d*s) == pytest.approx(finite, abs=1e-9)


def test_bootstrap_and_forecast_ranking_share_key_and_source_axes():
    import numpy as np
    pytest.importorskip("tokenizers")
    from research.diffusion.response import forecast, METHODS
    from research.diffusion.response_compare import compare

    rng = np.random.default_rng(411)
    x = rng.normal(size=(4, 3, 48))
    y = .1*rng.normal(size=x.shape) + x*np.array([-1., -.3, .1, 1.])[:, None, None]
    indices = rng.integers(0, 48, size=(100, 48))
    pred = forecast(x, y, indices)
    assert pred["order"] == list(METHODS[::-1])
    assert pred["stable"] and pred["skipped"] == 0
    actual = {m: {"d": i} for i, m in enumerate(METHODS)}
    result = compare(pred, actual)
    assert result["leader_matches"] and result["spearman"] == pytest.approx(1.)
    assert not forecast(x, np.ones_like(y), indices)["defined"]
