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
