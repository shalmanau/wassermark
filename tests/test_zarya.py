"""Small independent checks of permutation, causal cache ordering and hooks."""
from types import SimpleNamespace
import pytest
torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

from wassermark.zarya import END, MASK, MODES, Zarya, chat_text, schedule


def oracle(mode, n, length, steps, seed):
    """Literal distribution and the sort-by-random-offset reference, for B=1."""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        left = torch.tensor(length)
        widths = []
        dt = 1 / steps
        alpha = lambda t: .75 * (1.-.999*t)
        for t in torch.linspace(1., dt, steps):
            p = (alpha(t-dt)-alpha(t))/(1.-alpha(t))
            h = int(torch.distributions.Binomial(left, probs=p).sample())
            if 0 < h < left:
                left -= h
                widths.append(h)
        if mode == 'diffusion':
            widths.append(int(left))
        masked = torch.arange(n+length) >= n
        delta = .9 * torch.rand(1, n+length)
        if mode == 'sequential':
            delta[:, masked] = torch.linspace(1., 2., length)
        order = (masked + delta).argsort()[0]
        i = n + sum(widths)
        order[i:] = order[i:].sort().values
        if mode == 'sequential':
            widths = []
        return order.tolist(), widths+[1]*(length-sum(widths))


@pytest.mark.parametrize('mode', MODES[1:])
def test_zarya_schedule(mode):
    for seed in range(10):
        for length in (1, 5, 64):
            args = mode, 11, length, 16, seed
            assert schedule(*args) == oracle(*args)
            order, widths = schedule(*args, shuffle_prompt=False)
            assert order[:11] == list(range(11))
            assert sorted(order[11:]) == list(range(11, 11 + length))
            assert sum(widths) == length and min(widths) >= 1


class TinyTokenizer:
    @staticmethod
    def encode(*args, **kwargs):
        return SimpleNamespace(ids=[1, 2, 3])

    @staticmethod
    def decode(ids):
        return ''.join(chr(0x410+i) for i in ids)


@pytest.fixture(scope='module')
def tiny():
    from transformers import Qwen3Config, Qwen3ForCausalLM
    config = Qwen3Config(vocab_size=MASK+1, num_hidden_layers=1,
                         num_attention_heads=1, num_key_value_heads=1,
                         head_dim=8, hidden_size=8, intermediate_size=12)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(65)
        return Zarya(Qwen3ForCausalLM(config), TinyTokenizer())


MSG = [dict(role='user', content='Лёд?')]


@pytest.mark.parametrize('mode', MODES)
def test_cache_order_masks_and_eos(tiny, mode):
    responses, logits = [], []
    for cached in (True, False):
        seen, got = [MASK] * 8, []
        def select(row, index, prefix):
            assert prefix == seen[:index]
            got.append(row[:128].clone())
            seen[index] = END if index == 4 else index + 10
            return seen[index]
        output = tiny.generate(MSG, mode=mode, seed=715, max_new_tokens=8, steps=3,
                               use_cache=cached, pick=select)
        assert output['eos'] and output['ids'] == [10, 11, 12, 13]
        responses.append(output['events'])
        logits.append(torch.stack(got))
    assert responses[0] == responses[1]
    torch.testing.assert_close(*logits, atol=.00001, rtol=.00001)


def test_control_flags(tiny):
    assert chat_text(MSG) == '<|im_start|>user\nЛёд?<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n'
    assert chat_text(MSG, no_thinking=False).endswith('assistant\n')
    with pytest.raises(RuntimeError, match='cancelled'):
        tiny.generate(MSG, mode='mdm', cancelled=lambda: True)
    with pytest.raises(ValueError):
        tiny.generate(MSG, mode='mdm', pick=lambda *_: MASK)
    with pytest.raises(ValueError):
        chat_text([dict(role='user', content='<|im_end|>')])
