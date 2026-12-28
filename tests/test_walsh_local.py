"""Blind S5-L detection and matched B5/R2S border checks without downloading any models."""
from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pytest

from wassermark.clock_race import Classes
from wassermark.walsh_clock import Decoding, WalshClock
from wassermark.walsh_local import LocalClasses, PayloadReader, WalshLocal, automatic, cell


class Tiny:
    def encode(self, text, **kw):
        return SimpleNamespace(ids=[ord(t) for t in text])

    def decode(self, ids, **kw):
        return ''.join(chr(t) if 0 <= t < 128 else chr(97+t%26) for t in ids)


def test_local_event_addresses_one_to_one():
    classes = LocalClasses(Tiny())
    h = classes.histogram('ababa')
    assert list(h) == [cell((-1, 0), 97), cell((97, 0), 98), cell((98, 0), 97),
                       cell((97, 1), 98), cell((98, 1), 97)]
    assert h == classes.histogram('ABABA, .!!!')


@pytest.mark.parametrize('bits', [8, 16])
def test_local_race_and_hidden_fallback(bits):
    tok = Tiny()
    reader = WalshLocal(LocalClasses(tok), bytes(32), bits=bits)
    writer = WalshLocal(reader.classes, bytes(32), bits=bits, message=101)
    pr = np.full(5, .2)
    ids = list(range(97, 102))
    sampler = writer.sampler(np.random.default_rng(128))
    assert sampler.draw(pr, ids, [151665]) in ids
    assert not sampler.counts and not sampler.used
    sequence = []
    for _ in range(160):
        sequence.append(sampler.draw(pr, ids, sequence))
    text = tok.decode(sequence)
    assert sampler.counts == reader.classes.histogram(text)
    assert len(sampler.used) == 160
    # In this alphabet spaces would be explicit tokens, so add words using the lexical reader test.
    assert reader.detect(text).guess == 101
    assert reader.detect(text).accepted() is None
    with pytest.raises(ValueError):
        reader.sampler(np.random.default_rng(1))


def test_family_unknown_width_and_method():
    key = bytes(32)
    tok = Tiny()
    text = 'The house has seven windows and one old door.'
    reader = PayloadReader(tok, key)
    attempts = reader.candidates(text)
    assert attempts == reader.candidates(text.upper().replace(' ', '   '))
    for kind, cls, channel in [('clock', Classes, WalshClock), ('local', LocalClasses, WalshLocal)]:
        for bits in (8, 16):
            expected = channel(cls(tok), key, bits=bits).detect(text)
            assert expected == attempts[kind, bits]
    assert reader.detect('too short').accepted() is None
    attempts['local', 8] = Decoding(22, .001, 1, 50, 50)
    attempts['clock', 16] = Decoding(1523, .0003, 1, 45, 50)
    result = automatic(attempts)
    assert result.p == .0012 and result.accepted(.001) is None
    assert result.accepted() == ('clock', 16, 1523)
    assert automatic(attempts, 'local').p == .002
    attempts['clock', 8] = Decoding(7, .0003, 1, 50, 50)
    assert automatic(attempts).accepted() == ('clock', 8, 7)
    del attempts['local', 16]
    with pytest.raises(ValueError):
        automatic(attempts)


def test_r2s_widths_and_payloads():
    pytest.importorskip('torch')
    from research.walsh_clock import r2s
    for n in (1, 2, 31, 32, 33, 63, 64, 65, 512, 677):
        width = r2s.prompt_width([42]*n, 384, 2048)
        assert n+384 <= width < n+416
        assert width % 32 == 0
        with pytest.raises(ValueError):
            r2s.prompt_width([42]*n, 384, width-1)
    for i in range(6):
        for bits in (8, 16):
            expected = int(np.random.default_rng([55044, bits, i]).integers(1 << bits))
            for kind in ('clock', 'local'):
                assert r2s.parameters(kind+str(bits), i) == (kind, bits, expected)


@pytest.mark.parametrize('family', ['ar', 'fast'])
def test_tiny_pilot_exact_control_and_serialization(family):
    torch = pytest.importorskip('torch')
    pytest.importorskip('transformers')
    from transformers import Qwen2Config, Qwen2ForCausalLM
    from research.walsh_clock import r2s
    from wassermark.qwen25 import Qwen25, chat_text
    torch.manual_seed(8)
    config = Qwen2Config(vocab_size=151936, hidden_size=8, intermediate_size=16,
                         num_hidden_layers=1, num_attention_heads=2,
                         num_key_value_heads=1, max_position_embeddings=2048)
    config._attn_implementation = 'sdpa'
    net = Qwen25(Qwen2ForCausalLM(config), Tiny(), family)
    row = r2s.base.WARMUP
    classes = {'clock': Classes(net.tokenizer), 'local': LocalClasses(net.tokenizer)}
    user = 'Question: '+row['prompt']+'\nReference: '+row['support']
    expected = net.tokenizer.encode(chat_text(user, r2s.SYSTEM)).ids
    assert expected == r2s.base.prompt(net.tokenizer, row, r2s.SYSTEM)
    plain = r2s.base.generate(net, row, 'plain', 97702, None, 3299, limit=8, system=r2s.SYSTEM)
    for arm in r2s.ARMS:
        trial = r2s.generate(net, row, arm, 2, classes, limit=8)
        if arm == 'plain':
            for key, value in plain.items():
                if key not in ('seconds', 'sampler'):
                    assert trial[key] == value
        assert trial['seed'] == 97702 and trial['key'] == 3299
        assert trial['tokens'] <= 8 and trial['prompt_tokens'] == len(expected)
        assert json.loads(json.dumps(trial, allow_nan=False))['source'] == 'warmup'
