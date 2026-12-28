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


def test_draft_does_not_replace_real_masks():
    from research.fast_quality.draft import fill
    from wassermark.qwen25 import END
    prefix=[3,4,MASK,5,MASK]
    guesses=[10,20,30,40,50,60,70,80]
    assert fill(prefix,guesses,4)==[3,4,20,5,40]
    assert prefix==[3,4,MASK,5,MASK]
    assert fill(prefix,guesses,1) is None
    guesses[1]=END
    assert fill(prefix,guesses,4) is None
    assert fill([6,7,END],guesses,4) is None
    assert fill([MASK,6],guesses,6)==[50,6]


def test_draft_same_plain_and_local_at_full_prefix(net):
    from research.fast_quality import draft
    from wassermark.projector import QwenProjector
    import numpy as np
    tokens = torch.arange(151936,dtype=torch.float32)
    logits = -torch.abs((tokens-99)/3)
    for arm in ('local','plain'):
        one = draft.Sampler(net.tokenizer,1,arm)
        other = Tempered(net.tokenizer,arm,one.seed)
        other.reader = draft.base.reader(net.tokenizer,'local',one.key)
        other.project = QwenProjector(other.reader)
        for prefix in ([],[100],[100,MASK],[100,99],[MASK,32,104]):
            one.preview(torch.tensor([99]*8),4)
            assert one.draw(logits,prefix,grouped=False)==other.draw(logits,prefix,grouped=False)
        assert one.raced==other.raced
        np.testing.assert_equal(one.entropy,other.entropy)
    speculative=draft.Sampler(net.tokenizer,1,'draft')
    speculative.preview(torch.tensor([100]*8),4)
    speculative.draw(logits,[100,MASK],grouped=False)
    assert speculative.missing==speculative.filled==1


def test_draft_four_arms_serialize(net):
    from research.fast_quality import draft
    q=dict(draft.base.WARMUP,answer='heat')
    for arm in draft.ARMS:
        a=draft.generate(net,q,arm,3,limit=8)
        b=draft.generate(net,q,arm,3,limit=8)
        assert a['ids']==b['ids'] and a['seed']==58603 and a['key']==3313
        assert a['draft_matches']<=a['tentative']<=a['filled']<=a['unavailable']
        assert a['draft_matches']<=a['aligned']<=a['raced']
        assert json.loads(json.dumps(a,allow_nan=False))['arm']==arm
        if arm!='draft':
            assert not a['tentative']
