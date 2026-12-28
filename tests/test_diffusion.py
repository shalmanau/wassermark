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


def test_greedy_first_switch_margin_and_protected_candidates():
    import numpy as np
    pytest.importorskip("tokenizers")
    from research.diffusion.greedy import first_switch

    gaps = np.array([0., .1, .2, .5, .61, .8])
    weights = np.array([-.5, 2., 0., .5, .65, 2.])
    cls = np.array([1, 0, -1, 1, 1, 1])
    # First alternative is protected by the case/space constraint. The second
    # has no score, the last costs more than log(2), row 3 ties at delta=0.5.
    result = first_switch(gaps, weights, cls)
    assert result["competitors"] == 2 and result["tau"] == .5
    assert result["any_delta"] and not result["switch"]
    weights[4] = 1.
    result = first_switch(gaps, weights, cls)
    assert result["switch"] and result["tau"] == pytest.approx(.61 / 1.5)
    assert result["regret"] == .61 and result["gain"] == 1.5
    weights[0] = 0.
    assert first_switch(gaps, weights, cls)["tau"] is None


def test_greedy_clean_trace_switch_predicts_first_divergence():
    import numpy as np
    pytest.importorskip("tokenizers")
    from research.diffusion.greedy import DELTA, MAX_GAP, first_switch

    rng = np.random.default_rng(132)
    # Four binary decisions whose future logits depend on the full prefix.
    def decode(scores, weights, delta):
        state = 0
        out, switches = [], []
        for _ in range(4):
            x, w = scores[state], weights[state]
            i = int(x.argmax())
            order = [i, 1-i]
            gap = x[i]-x[1-i]
            switches.append(first_switch(np.array([0., gap]), w[order], np.ones(2))["tau"])
            if gap <= MAX_GAP and x[1-i]+delta*w[1-i] > x[i]+delta*w[i]:
                i = 1-i
            state = 2*state+1+i
            out.append(i)
        return out, switches

    for _ in range(128):
        scores, weights = rng.normal(size=(2, 15, 2))
        clean, tau = decode(scores, weights, 0.)
        marked, _ = decode(scores, weights, DELTA)
        assert (clean != marked) == any(t is not None and t < DELTA for t in tau)


def test_greedy_observer_tracks_fast_boundary_and_hidden_tokens(monkeypatch, tmp_path):
    import numpy as np
    from types import SimpleNamespace
    pytest.importorskip("transformers")
    from research.diffusion.greedy_trace import TraceQwen, BOUNDARY, CONFIDENT, FALLBACK, save_trace
    from wassermark.qwen25 import Qwen25, END

    def fake_block(self, ids, padding, positions, *, cache=None, update=False):
        past = 0 if cache is None else cache.get_seq_length()
        targets = past+positions[None, :]+1-padding[:, None]
        labels = torch.where(targets >= torch.tensor([34,39,65,41])[:, None], END, 42)
        logits = torch.full((*labels.shape, END+1), -20.)
        logits.scatter_(2, labels[:, :, None], 10)
        # A low-confidence slot can be filled after simultaneous EOS, and
        # forces a second pass instead of a fully parallel reveal.
        logits[..., 64] = torch.where(targets == 33, 9.9, -20.)
        state = SimpleNamespace(get_seq_length=lambda: past+ids.size(1)) if update else cache
        return logits, state

    monkeypatch.setattr(Qwen25, "block_logits", fake_block)
    net = object.__new__(TraceQwen)
    net.model = SimpleNamespace(config=SimpleNamespace(max_position_embeddings=256))
    net.family, net.device = "fast", torch.device("cpu")
    prompts = [[3]*n for n in (31, 32, 41, 12)]
    out, calls = net.sample_fast(prompts, max_new_tokens=26)
    assert out == [[42]*n for n in (3, 7, 24, 26)]
    path = tmp_path/"batch.npz"
    save_trace(path, net.events)
    with np.load(path, allow_pickle=False) as data:
        assert data["step"].max() <= calls
        assert {BOUNDARY, CONFIDENT, FALLBACK} == set(data["kind"])
        assert len(data["row"]) > sum(map(len, out))+3
        assert (data["ids"][:, 0] == data["native"]).all()
        assert data["logits"].shape == (len(net.events), 64)


def test_greedy_observer_tracks_ar_stopping_and_removes_hook():
    import numpy as np
    from types import SimpleNamespace
    pytest.importorskip("transformers")
    from research.diffusion.greedy_trace import TraceQwen, FIELDS
    from research.diffusion.greedy_eval import events, opportunities
    from wassermark.qwen25 import END, PAD

    class LM(torch.nn.Module):
        device = torch.device("cpu")

        def forward(self, step):
            scores = torch.full((2, 1, END+1), -15.)
            scores[0, 0, (42, END, PAD)[step]] = 10
            scores[1, 0, (43, 41, END)[step]] = 10
            return SimpleNamespace(logits=scores)

        def generate(self, input_ids, **kwargs):
            emitted = [self(i).logits[:, -1].argmax(-1) for i in range(3)]
            return torch.cat((input_ids, torch.stack(emitted, dim=1)), dim=1)

    net = TraceQwen(LM(), None, "ar")
    out, calls = net.sample_ar([[18], [3, 5]])
    assert out == [[42], [43, 41]] and calls == 3 and len(net.events) == 5
    assert not net.model._forward_hooks
    data = {k: np.asarray(v) for k, v in zip(FIELDS, zip(*net.events, strict=True), strict=True)}
    outputs = [dict(ids=seq) for seq in out]
    weights, classes = np.ones(256), np.zeros(256)
    rows = events(data, "ar", outputs, calls, weights, classes)
    assert opportunities(rows)["switch"] == 0
    assert all(r[-1]["status"] == "stop" for r in rows)
    outputs[0]["ids"][0] = 123
    with pytest.raises(ValueError, match="does not replay"):
        events(data, "ar", outputs, calls, weights, classes)


def test_greedy_segmentation_certifies_only_unique_bpe_paths():
    pytest.importorskip("tokenizers")
    from research.diffusion.greedy_eval import segmentations

    vocab = {"a", "ab", "b", "bc", "c", "Ġa"}
    assert segmentations("abc", 2, vocab, 2) == 2  # ab+c or a+bc
    assert segmentations("abc", 3, vocab, 2) == 1
    assert segmentations(" abc", 2, vocab, 2) == 1
    assert segmentations("abc", 1, vocab, 2) == 0
    assert segmentations("\ufffd", 1, vocab, 2) is None


def test_companion_worker_matches_complete_batches_and_schedule(tmp_path):
    import numpy as np
    pytest.importorskip("transformers")
    from research.diffusion.worker import OFFSETS, schedule, equal_draw

    pairs = list(schedule())
    assert len(set(pairs)) == len(pairs) == 13
    assert sorted(OFFSETS) == [144, 192, 240]
    a, b = tmp_path/"a.npz", tmp_path/"b.npz"
    x = dict(_signature="fixed", ids=np.arange(4), kl=np.zeros(4), base_nll=np.ones(4))
    np.savez(a, **x, duration=100.)
    np.savez(b, **x, duration=200.)
    assert equal_draw(a, b) == 4
    x["kl"][0] = np.nextafter(0., 1.)
    np.savez(b, **x, duration=200.)
    with pytest.raises(ValueError, match="Different draw"):
        equal_draw(a, b)


@pytest.mark.parametrize("law", ["gaussian", "sphere3"])
def test_random_key_local_power_and_abstention_match_quadrature(law):
    import math
    import numpy as np
    from scipy.integrate import quad
    from scipy.special import expit
    from scipy.stats import norm
    pytest.importorskip("tokenizers")
    from research.diffusion.random_key import local_terms, path_features, power

    # Position 1 committed first. It sets the scale of the next two logits.
    # Three output directions are +/-e1 and the fourth output abstains.
    first = np.array([-1., -1., 1., 1.])
    second = np.array([-1., 1., -1., 1.])
    amt = np.array([.5, .5, 2., 2.])
    sign = np.array([1., 1., 0., -1.])
    basis = np.eye(3)[0]
    weights = np.array([-1., 1., -.5, .5, -2., 2.])[:, None]*basis*math.sqrt(3)
    completion = np.array([[2, 0], [3, 0], [4, 1], [5, 1]])
    positions = np.zeros((4, 1), dtype=int)
    scores = np.zeros((4, 1, 2))
    steps = [(positions+1, np.tile([0, 1], (4, 1, 1)), scores),
             (positions, np.array([[2, 3], [2, 3], [4, 5], [4, 5]])[:, None, :], scores)]
    s, c = path_features(completion, steps, weights)
    np.testing.assert_allclose(s[:, 0], first+amt*second)
    np.testing.assert_allclose(c[:, 0, 0], 1+amt**2)
    means = {k: a.mean() for k, a in local_terms(s, c, sign[:, None]*basis).items()}
    alpha = .10
    expected = power(means, alpha, law)
    upper = np.inf if law == "gaussian" else math.sqrt(3)

    def actual(delta):
        def weighted_density(x):
            g1 = x*sign
            p = expit(2*delta*g1*first)*expit(2*delta*g1*second*amt)
            density = norm.pdf(x) if law == "gaussian" else 1/(2*math.sqrt(3))
            return density*p[sign != 0].sum()
        return quad(weighted_density, expected["threshold"], upper, epsabs=1e-14, epsrel=1e-14)[0]

    h = 2.e-4
    lower, base, higher = actual(-h), actual(0.), actual(h)
    assert base == pytest.approx(expected["baseline"], abs=1e-12)
    assert (higher-lower)/(2*h) == pytest.approx(expected["first"], abs=1e-6)
    assert (higher+lower-2*base)/(h*h) == pytest.approx(expected["second"], abs=1e-6)


def test_random_key_fpr_variance_accepts_equal_opposite_and_zero_directions():
    import numpy as np
    pytest.importorskip("tokenizers")
    from research.diffusion.random_key import geometry

    e = np.eye(3)[0]
    v = np.stack((e, e, -e, 0*e))
    for alpha in (.01, .001):
        sample = geometry(v, alpha)
        # Two rejections on g1>z, one on g1<-z, none on the remaining keys.
        exact = 5*alpha/16-(3*alpha/4)**2
        assert sample["fixed_rows_fpr_key_sd"]**2 == pytest.approx(exact, abs=1e-12)


def test_sensitivity_paired_resampling_order_and_ties():
    import numpy as np
    pytest.importorskip("transformers")
    from research.diffusion.sensitivity import paired_bootstrap

    z = np.random.default_rng(42)
    d = z.normal(size=(4, 3, 10))
    c = z.normal(size=(4, 3, 21))
    d[:3], c[:3] = d[0], c[0]
    p, q = np.arange(10), np.arange(21)+100
    a = paired_bootstrap(d, c, p, q, draws=72)
    b = paired_bootstrap(d[..., ::-1], c[..., ::-1], p[::-1], q[::-1], draws=72)
    assert a == b
    assert a["intervals_usable"] and a["skipped"] == 0
    assert all(v == pytest.approx(1/3) for v in a["strongest_control_frequency"].values())
    assert a["h2_minus_best"] == pytest.approx(a["d"]["h2"] - a["d"]["unigram"])
    with pytest.raises(ValueError, match="Duplicated"):
        paired_bootstrap(d, c, p*0, q)
    with pytest.raises(ValueError, match="Constant calibration"):
        paired_bootstrap(d, 0*c, p, q)


def test_sensitivity_blank_detection_preserves_denominators():
    import numpy as np
    pytest.importorskip("transformers")
    from research.diffusion.sensitivity import audit_point, score_groups

    class Detector:
        @staticmethod
        def score(texts, language):
            return np.array([len(t.strip()) for t in texts]), 0

    def row(en, de):
        return dict(en=en, de=de, cut=en)
    pools = dict(calibration=[row("ab", "abc"), row("cd", "xy")],
                 negative=[row(" ", "abc"), row("z", "")],
                 marked=[row("abc", "def"), row(" ", "abc"), row("z", "")])
    scores, blanks = score_groups(Detector(), pools)
    item = dict(view="de", threshold_from="en", nominal_fpr=0.4,
                threshold_strict_gt=2, tpr=dict(k=2, n=3), fpr=dict(k=1, n=2))
    changes = audit_point(item, scores, blanks)
    assert changes == dict(tpr=dict(previous=2, abstaining=1, n=3),
                           fpr=dict(previous=1, abstaining=0, n=2))
    with pytest.raises(ValueError, match="threshold"):
        audit_point(dict(item, threshold_strict_gt=3), scores, blanks)
    with pytest.raises(ValueError, match="numerator"):
        audit_point(dict(item, tpr=dict(k=2, n=2)), scores, blanks)


def test_sensitivity_web_sequences_short_and_unordered(tmp_path, monkeypatch):
    import json
    from types import SimpleNamespace
    pytest.importorskip("transformers")
    from research.diffusion.sensitivity import web_fragments, DATA, digest

    class Tok:
        def encode(self, text):
            return SimpleNamespace(ids=list(text))

        def decode(self, ids):
            return "".join(ids)

    path = tmp_path / "c4.json"
    path.write_text("".join(json.dumps(dict(natural_text=s))+"\n" for s in ("a"*36, "", "xyz")))
    with pytest.raises(ValueError, match="C4 version"):
        web_fragments(path, [2, 0, 1], Tok())
    monkeypatch.setitem(DATA, "processed_c4.json", ("", digest(path)))
    texts, counts = web_fragments(path, [2, 0, 1], Tok())
    assert texts == ["xyz", "a"*32, ""]
    assert counts == dict(n=3, blank=1, short=2, replacement_char=0)
    with pytest.raises(ValueError, match="Missing"):
        web_fragments(path, [1, 1], Tok())


def test_presentation_filters_keep_every_original_observation():
    pytest.importorskip("transformers")
    from research.diffusion.quality_sensitive import flags

    items = [dict(en="ABC", de="XYZ", repeat3=n/30, retokenized_changed=False)
             for n in (0, 6, 7, 0, 0, 0, 0)]
    items[3]["en"] = "\ufffd"
    items[4]["en"] = " "
    items[5]["de"] = "\ufffd"
    items[6]["retokenized_changed"] = True
    assert flags(items, 'en').sum(-1).tolist() == [7, 5, 4, 3, 2]
    assert flags(items, 'de').sum(-1).tolist() == [7, 4, 3, 2, 1]
