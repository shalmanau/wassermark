"""Small CPU scheduler and identity checks, independent of GFusion and Qwen downloads."""
from __future__ import annotations

import json
from types import SimpleNamespace
import pytest

torch = pytest.importorskip('torch')
pytest.importorskip('transformers')

from research.fast_quality.cool import ARMS, Tempered, generate, reveal
from research.fast_quality.reference import prepare
from wassermark.qwen25 import MASK, Qwen25


class Tiny:
    def encode(self, text, **kw):
        return SimpleNamespace(ids=[ord(t) for t in text])

    def decode(self, ids, **kw):
        return ''.join(chr(t) if 0 <= t < 128 else chr(97+t%26) for t in ids)


@pytest.fixture(scope='module')
def net():
    from transformers import Qwen2Config, Qwen2ForCausalLM
    config = Qwen2Config(vocab_size=151936, hidden_size=8, intermediate_size=16,
                         num_hidden_layers=1, num_attention_heads=2,
                         num_key_value_heads=1, max_position_embeddings=2048)
    config._attn_implementation = 'sdpa'
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(1105)
        return Qwen25(Qwen2ForCausalLM(config), Tiny(), 'fast')


def test_d5_selects_partial_blocks_including_final_slot():
    for n in (29, 430, 541, 692):
        past, pos, (original, partial) = prepare([6]*n)
        assert past == n//32*32 and original.shape == (1, past+32)
        assert bool((original[0, n:] == MASK).all())
        assert not bool((partial[0, n:] == MASK).all())
        assert pos[0] == max(n-1 if not past else past-1, 0)
        assert int(pos[-1]) == past+31


@pytest.mark.parametrize('size', [31, 32, 33, 39, 93])
def test_greedy_paths_match(net, size):
    prompt = [70]*size
    writer = Tempered(net.tokenizer, 'greedy', 1110)
    actual, calls = reveal(net, prompt, writer, 16)
    expected, n = net.sample_fast([prompt], max_new_tokens=16)
    assert expected == [actual] and calls == n
    assert writer.decisions+writer.boundary >= len(actual)


def test_same_seed_and_serialization(net):
    src = {'source':'test', 'prompt':'How?', 'support':'Use the facts.'}
    for arm in ARMS:
        a = generate(net, src, arm, 0, limit=8)
        b = generate(net, src, arm, 0, limit=8)
        assert a['ids'] == b['ids']
        assert a['tokens'] <= 8 and a['aligned'] <= a['raced']
        assert json.loads(json.dumps(a, allow_nan=False))['arm'] == arm
