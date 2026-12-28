"""No downloads. The state-transition tests use scripted logits."""
from types import SimpleNamespace
import pytest

torch = pytest.importorskip("torch")

from wassermark.qwen3 import END_TEXT, IM_END, IM_START, MASK, ORDINARY, Qwen3, chat_text, preserve_stop


class TinyAR:
    device = torch.device("cpu")
    config = SimpleNamespace(max_position_embeddings=2048)

    def eval(self):
        return self

    def __call__(self, *, input_ids, past_key_values, use_cache, logits_to_keep, attention_mask, position_ids):
        index = 0 if past_key_values is None else past_key_values
        assert use_cache and logits_to_keep == 1
        assert position_ids.shape == input_ids.shape
        assert attention_mask.shape[1] >= input_ids.shape[1]
        logits = torch.zeros(len(input_ids), 1, MASK + 1)
        logits[..., MASK] = 100
        logits[..., IM_START] = 90
        logits[..., 8:10] = 15
        if index == 2:
            logits[..., IM_END] = 30
        return SimpleNamespace(logits=logits, past_key_values=index + 1)


def tiny_denoiser(x, valid, positions):
    assert torch.all(x.gather(1, positions) == MASK)
    logits = torch.zeros(*positions.shape, MASK + 1)
    logits[..., MASK] = 100
    logits[..., IM_START] = 90
    logits[..., 8:10] = 15
    # Position 2 in a continuation after a 3-token prefix. The high-confidence
    # EOS is committed before the two lower-confidence earlier token positions.
    logits[..., IM_END] = (positions == 5).float() * 30
    return logits


def test_normalization_keeps_stop_probabilities_exact():
    raw = torch.tensor([[[2., 4., 1., 1.], [1., -1., 2., 0.]]], dtype=torch.float64)
    shift = torch.tensor([[[3., -2., 1., 2.], [3., -2., 8., 4.]]], dtype=torch.float64)
    choices = torch.tensor([[[9, 10, END_TEXT, IM_END], [END_TEXT, IM_END, 2, 4]]])
    corrected = preserve_stop(raw, shift, choices)
    assert torch.equal(corrected[choices >= ORDINARY], torch.zeros(4, dtype=torch.float64))
    p = raw.softmax(-1)
    q = (raw + corrected).softmax(-1)
    assert torch.allclose(p[choices >= ORDINARY], q[choices >= ORDINARY], atol=1e-12, rtol=0)
    assert q[0, 0, 0] > p[0, 0, 0]
    assert torch.equal(preserve_stop(raw, shift*0, choices), shift*0)


def test_single_turn_template_without_thinking():
    assert chat_text("Hello", None) == (
        "<|im_start|>user\nHello<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )


@pytest.mark.parametrize("family", ["ar", "mdlm"])
def test_finish_at_first_stop_but_complete_diffusion_block(family):
    net = Qwen3(TinyAR(), None, family)
    net.masked_logits = tiny_denoiser
    kwargs = {} if family == "ar" else dict(steps=4, block_size=4)
    output = net.sample([[2, 3, 4], [8]], max_new_tokens=8, top_k=16, temperature=0, **kwargs)
    assert output.lengths.tolist() == [2, 2]
    assert output.ids[:, :2].lt(ORDINARY).all()
    assert output.ids[:, 2].eq(IM_END).all()
    assert output.computed == (3 if family == "ar" else 4)
    assert output.steps == (3 if family == "ar" else 2)


@pytest.mark.parametrize("family", ["ar", "mdlm"])
def test_lexical_bias_and_zero_control(family):
    net = Qwen3(TinyAR(), None, family)
    net.masked_logits = tiny_denoiser
    kwargs = dict(max_new_tokens=4, temperature=0.8, stop_at_eos=False, top_k=8)
    x = [[4, 3, 2]]
    base = net.sample(x, **kwargs)
    weights = torch.zeros(ORDINARY)
    blank = net.sample(x, bias=weights, **kwargs)
    assert torch.equal(base.ids, blank.ids)
    assert blank.kl.eq(0).all()
    weights[8] = 90
    boosted = net.sample(x, bias=weights, **kwargs)
    assert boosted.ids.eq(8).all() and boosted.kl.gt(0).all()
    assert boosted.lengths.item() == 4


def test_invalid_block_budget():
    net = Qwen3(TinyAR(), None, "mdlm")
    for steps, size in ((3, 4), (0, 1), (12, 4), (2, 3)):
        with pytest.raises(ValueError):
            net.sample([[1]], max_new_tokens=8, steps=steps, block_size=size)


def test_predictive_bidir_preview_does_not_commit_unresolved_slots():
    net = Qwen3(TinyAR(), None, "mdlm")
    net.masked_logits = tiny_denoiser
    seen = []

    def bias(state, positions, candidates):
        seen.append(state.clone())
        return torch.zeros_like(candidates, dtype=torch.float32)

    kwargs = dict(max_new_tokens=8, steps=4, block_size=4, temperature=.8,
                  top_k=8, stop_at_eos=False, seed=3)
    x = [[1, 2, 3]]
    plain = net.sample(x, **kwargs)
    paired = net.sample(x, bias=bias, predict_neighbors=True, **kwargs)
    assert torch.equal(plain.ids, paired.ids)
    assert seen[0][:, :4].lt(ORDINARY).all()
    assert seen[0][:, 4:].ge(ORDINARY).all()
    assert seen[2].lt(ORDINARY).all()


def test_conditional_kl_matches_direct_calculation_with_stop_mass():
    pytest.importorskip("tokenizers")
    from research.diffusion.qwen_marks import fit_delta

    logits = torch.tensor([[2., 4., 1., 1.], [1., -1., 2., 0.]], dtype=torch.float64)
    shifts = torch.tensor([[3., -2., 1., 2.], [3., -2., 8., 4.]], dtype=torch.float64)
    ids = torch.tensor([[9, 10, END_TEXT, IM_END], [END_TEXT, IM_END, 2, 4]])
    fit = fit_delta(logits.numpy(), shifts.numpy(), (ids < ORDINARY).numpy())
    assert fit["reached"]
    delta = preserve_stop(logits, shifts * fit["delta"], ids)
    p = logits.log_softmax(-1)
    q = (logits + delta).log_softmax(-1)
    assert (q.exp() * (q - p)).sum(-1).mean().item() == pytest.approx(.08, abs=2e-6)


@pytest.mark.parametrize("family", ["ar", "mdlm"])
def test_sciq_driver_matches_clean_and_excludes_hidden_tails(family, tmp_path):
    pytest.importorskip("tokenizers")
    from research.diffusion.qwen_marks import Trace
    from research.diffusion.qwen_pilot import draw, settings, summarize
    from research.qwen.prepare import SYSTEM

    class Tok:
        def encode_batch(self, texts, add_special_tokens):
            assert all(SYSTEM in s and "gold" not in s for s in texts)
            return [SimpleNamespace(ids=[1, 2, 3]) for _ in texts]

        def decode_batch(self, seqs, skip_special_tokens):
            return [" ".join(map(str, seq)) for seq in seqs]

    net = Qwen3(TinyAR(), Tok(), family)
    net.masked_logits = tiny_denoiser
    inputs = [dict(source="item1", prompt="Question", answer="gold")]
    trace = Trace()
    seed = 41_017
    records, stats = draw(net, inputs, seed, trace=trace)
    clean = list(net.generate(inputs, seed=seed, system=SYSTEM, **settings(family)))
    assert records[0]["completion"] == clean[0]["completion"]
    assert records[0]["n_tokens"] == 2 and records[0]["through_stop"] == 3
    assert not records[0]["hit_limit"] and not records[0]["answer_present"]
    summary = summarize(records, [stats])
    assert summary["visible_tokens"] == 2
    assert summary["computed_tokens"] == (3 if family == "ar" else 16)
    assert summary["kl"] == 0.
    trace.save(tmp_path / "trace.npz")
    mark = SimpleNamespace(bias=lambda delta: (torch.arange(ORDINARY) % 2).float() * delta)
    result = trace.calibrate(mark)
    assert result["states"] == 3 and result["reached"]


def test_sciq_crossfit_excludes_the_current_block_and_rejects_ties():
    import numpy as np
    pytest.importorskip("tokenizers")
    from research.diffusion.qwen_report import crossfit, BLOCK, N

    null = np.arange(N, dtype=float)
    marked = np.full(N, N - 3.)
    result = crossfit(null, marked, null)
    # First five 64-question blocks are tied with the third-highest score of
    # their held-out controls. Only the last block passes its lower threshold.
    assert result["tp"] == result["fp"] == BLOCK
    assert result["strict_gt"] == [381.] * 5 + [317.]
    with pytest.raises(ValueError):
        crossfit(null[:-1], marked, null)


def test_sciq_joint_gate_retains_the_worst_pair_across_models_and_methods():
    import numpy as np
    pytest.importorskip("tokenizers")
    from research.diffusion.qwen_report import joint_gate, N, FAMILIES, METHODS

    z = np.linspace(-1., 1., N)
    z /= z.std(ddof=1)
    pairs = {(family, method): (z, z + (.8 if method == "h2" else .4))
             for family in FAMILIES for method in METHODS}
    gate = joint_gate(pairs, draws=40)
    assert gate["passed"] and gate["min_gain"] == pytest.approx(.4)
    pairs["mdlm", "dmark_predict"] = (z, z+.7)
    gate = joint_gate(pairs, draws=40)
    assert gate["min_gain"] == pytest.approx(.1) and not gate["passed"]


def test_original_bpe_repeat_bound_dominates_every_segmentation():
    from itertools import product
    pytest.importorskip("tokenizers")
    from research.diffusion.qwen_engineering import upper_bound

    vocab = {"a", "b", "ab", "ba", "aa"}
    for n in (3, 4, 5):
        by_string = {}
        for parts in product(vocab, repeat=n):
            text = "".join(parts)
            triples = list(zip(parts, parts[1:], parts[2:]))
            repeated = (len(triples)-len(set(triples)))/len(triples)
            by_string[text] = max(repeated, by_string.get(text, 0.))
        for text, worst in by_string.items():
            assert worst <= upper_bound(text, n, vocab, width=2) <= 1.
    assert upper_bound("\ufffd", 4, vocab, width=2) == 1.


def test_fact_runner_uses_only_question_and_reference_and_preserves_ids():
    pytest.importorskip("transformers")
    from research.diffusion.qwen_fact import generate, input_text, metrics

    class Tok:
        def encode_batch(self, texts, add_special_tokens):
            assert all("Question\n" in s and "Correct answer\nwater" in s for s in texts)
            assert all("distractor" not in s for s in texts)
            return [SimpleNamespace(ids=[1, 2, 3]) for _ in texts]

        def decode_batch(self, seqs, skip_special_tokens):
            return ["Liquid water" for _ in seqs]

    rows = [dict(source=str(i), prompt=f"What {i}?", answer="water") for i in range(24)]
    assert "distractor" not in input_text(dict(**rows[0], extra="distractor"))
    outputs = list(generate(Qwen3(TinyAR(), Tok(), "ar"), rows))
    assert [r["source"] for r in outputs] == [r["source"] for r in rows]
    assert [outputs[i]["seed"] for i in (0, 8, 16)] == [41041, 41049, 41057]
    stats = metrics(outputs)
    assert stats["formal_gate"] and stats["answer_present"] == 24 and stats["bare_answer"] == 0
    assert stats["mean_new_word_fraction"] == .5
