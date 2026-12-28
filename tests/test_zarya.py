"""Small independent checks of permutation, causal cache ordering and hooks."""
from types import SimpleNamespace
import pytest
torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

from wassermark.zarya import END, MASK, MODES, Zarya, _confirmed, chat_text, schedule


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


@pytest.mark.parametrize('mode', MODES+('block',))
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

def test_block_confirmation():
    scores = torch.zeros(4, MASK+1)
    scores[2, 1] = 50
    scores[3, MASK] = 100
    assert _confirmed(scores, .9) == [0, 2]
    assert _confirmed(scores, 0.) == [0, 1, 2, 3]


def test_block_partial_end(tiny):
    calls = []
    def select(row, index, prefix):
        calls.append(index)
        return index + 10
    output = tiny.generate(MSG, mode='block', max_new_tokens=10, block_size=4,
                           threshold=0., pick=select)
    assert calls == list(range(10))
    assert output['calls'] == 3 and not output['eos']
    assert [r['step'] for r in output['events']] == [1]*4 + [2]*4 + [3]*2


def test_verify_shift_and_force_first():
    from research.zarya.slots import _extend
    x = torch.tensor([2, 1, 0, 3])
    scores = torch.zeros(4, 4)
    scores[0, 1] = 4
    scores[2, 3] = 4
    assert _extend(scores, x, 0, .3, 1.) == 2
    assert _extend(scores, x, 2, .3, 1.) == 4
    assert _extend(scores, x, 3, .3, 1.) == 4
    scores.zero_()
    assert _extend(scores, x, 0, .25, 1.) == 1


@pytest.mark.parametrize('threshold, expected', [(0., 4), (1., 16)])
def test_slots(tiny, threshold, expected):
    from research.zarya.slots import slotted
    outputs = []
    for cached in (True, False):
        # Do not expose the synthetic vocabulary as UTF code points.
        result = slotted(tiny, MSG, seed=3, max_new_tokens=8, slot_size=4,
                         token_threshold=threshold, use_cache=cached)
        assert result['calls'] == expected
        outputs.append(result['ids'])
    assert outputs[0] == outputs[1]


def test_entropy_uses_lowest_entropy_without_first():
    from research.zarya.entropy import EntropyZarya
    s = torch.zeros(4, MASK+1)
    s[3, 5] = 50
    s[2, 4] = 11
    s[1, 3] = 7
    s[0, MASK] = 100
    assert EntropyZarya.confirm_block(s, .9) == [2, 3]
    assert EntropyZarya.confirm_block(s[:1], .9) == [0]


def test_nonprefix_cache_and_order(tiny):
    class ReverseZarya(Zarya):
        @staticmethod
        def confirm_block(logits, threshold):
            return [logits.shape[0]-1]
    net = ReverseZarya(tiny.model, tiny.tokenizer)
    results, rows = [], []
    for cached in (True, False):
        seen = []

        def choose(row, position, prefix):
            seen.append(row)
            return position+1
        data = net.generate(MSG, mode='block', max_new_tokens=8, block_size=4,
                            pick=choose, use_cache=cached)
        assert [e['position'] for e in data['events']] == [3, 2, 1, 0, 7, 6, 5, 4]
        assert [e['ready'] for e in data['events']] == [False]*3+[True]+[False]*3+[True]
        results.append(data['ids'])
        rows.append(torch.stack(seen))
    assert results[0] == results[1] == list(range(1, 9))
    torch.testing.assert_close(*rows, atol=.00001, rtol=.00001)


def test_zarya_4b_omitted_layers_follow_native_config():
    from wassermark.zarya import backbone_config
    params = dict(model_type='zarya', mask_token_id=MASK, alpha_0=.75,
                  noise_eps=.001, tie_word_embeddings=True, time_conditioning=False,
                  diffusion_attn_mode='causal', sequential_attn_mode='causal',
                  diffusion_shuffle=True, sequential_shuffle=True,
                  use_sliding_window=False, sliding_window=None, num_hidden_layers=36)
    assert backbone_config(params).layer_types == ['full_attention']*36
    explicit = dict(params, layer_types=['full_attention']*36)
    assert backbone_config(explicit).layer_types == ['full_attention']*36
    with pytest.raises(ValueError):
        backbone_config(dict(params, use_sliding_window=True))
    with pytest.raises(ValueError):
        backbone_config(dict(params, layer_types=['sliding_attention']*36))
