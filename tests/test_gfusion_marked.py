"""Small checks for the D4b sampler. No external weights, text or network required."""
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import os

import numpy as np
import pytest

torch = pytest.importorskip('torch')
pytest.importorskip('transformers', minversion='4.57.6')

from research.gfusion.audit import canonical, row
from research.gfusion import core
from research.gfusion.check import tiny
from research.gfusion.marked import ARMS, LIMIT, Sampler, NativeRace, message, questions, secret
from wassermark.local_race import LocalRace
from wassermark.walsh_local import LocalClasses, WalshLocal
from wassermark.wordcode import lexical_text


class Alphabet:
    def encode(self, text, **kw):
        return SimpleNamespace(ids=[ord(t) for t in text])

    def decode(self, ids, **kw):
        return ''.join(chr(97+t%26) if t != 2 else '</s>' for t in ids)


def test_native_project_excludes_end_even_if_spelling_contains_letters():
    race = NativeRace(Alphabet(), bytes(32), None)
    a, choices = race.project([77], [0, 1, 2, 12, 73, 128000])
    assert choices == [None, None, None, 109, 118, None]
    assert a == (122, 0)
    assert a == row(canonical(race.tok, race.tok.decode([77])))


def test_marked_trajectory_uses_only_confirmed_left_slots(monkeypatch):
    net = tiny()

    def fake(net, ids, cache, *, keep=False):
        if keep:
            return None
        values = torch.zeros((1, 4, 96))
        values[0, 1, 4] = 12.
        values[0, 2, 2] = 15.
        values[0, 3, 3] = 7.
        return values

    monkeypatch.setattr(core, 'block_forward', fake)
    for arm in ARMS:
        sampler = Sampler(Alphabet(), 0, arm, vocab=95, mask=95)
        prompt = [1, 7, 76, 80, 14]
        out = core.decode(net, prompt, limit=9, block_size=4, mask=95, gamma=0, sampler=sampler)
        assert out['ids'] == [4] and out['eos']
        assert sampler.off_prefix == 1
        assert out['events'][0]['position'] == 1 and out['events'][1]['position'] == 0
        record = sampler.record(0, prompt, out)
        assert record['length'] == 1 and record['computed'] == 2
        json.dumps(record, allow_nan=False)


def test_sorted_draw_uses_fixed_logits(monkeypatch):
    net = tiny()

    def fake(net, ids, cache, *, keep=False):
        if keep:
            return None
        logits = torch.zeros(1, 4, 96)
        for t in range(4):
            logits[0, t, 3+t] = 26.+t*2
        return logits

    monkeypatch.setattr(core, 'block_forward', fake)
    prompt = [1, 7, 76, 80, 14]
    greedy = core.decode(net, prompt, limit=11, block_size=4, mask=95)
    assert greedy['events'][0]['position'] > 0
    for arm in ARMS:
        sampler = Sampler(Alphabet(), 0, arm, vocab=95, mask=95)
        out = core.decode(net, prompt, limit=11, block_size=4, mask=95, sampler=sampler)
        assert greedy['ids'] == out['ids'] and greedy['calls'] == out['calls']
        assert sampler.off_prefix == 0
        assert sorted(e['position'] for e in out['events']) == [e['position'] for e in out['events']]


def test_hidden_skips_and_payload_codes():
    logits = torch.ones(96)
    tok = Alphabet()
    for arm in ARMS:
        s = Sampler(tok, 5, arm, vocab=95, mask=95)
        assert 2 <= s.draw(logits, [95]) < 95
        assert not s.used and not s.raced
        assert s.payload == (message(5) if arm == 'local8' else None)
        assert s.key == 3299
        s.draw(logits, [])
        if arm == 'local8':
            field = WalshLocal(LocalClasses(tok), secret(3299), bits=8, message=message(5))
            code = next(iter(field.classes.histogram('a')))
            assert s.race.uniform((-1, 0), 97) == field.uniform(code, 0)
        elif arm == 'local':
            assert s.race.uniform((-1, 0), 97) == LocalRace(tok, secret(3299)).uniform((-1, 0), 97)


def test_known_questions():
    lines = questions()
    assert len(set(lines)) == 6 and all(q.count('\n') == 1 for q in lines)
    assert LIMIT == 288


def test_native_preflight_and_frozen_projection():
    if not os.environ.get('GFUSION_DATA'):
        pytest.skip('Use GFUSION_DATA to include the verified native tokenizer')
    folder = Path(os.environ['GFUSION_DATA'])
    tok, initial = core.prepare(folder, questions())
    assert list(map(len, initial)) == [1061, 1066, 1065, 1063, 1063, 1058]
    assert all((len(p)+LIMIT+31)//32*32 == 1376 for p in initial)
    race = NativeRace(tok, bytes(32), None)
    for text in questions():
        ids = tok.encode(text, add_special_tokens=False).ids
        expected = race.ids(text)
        assert expected == canonical(tok, text)
        assert expected == race.ids(lexical_text(text).upper())
        assert LocalRace.addresses(expected) == [row(expected[:i]) for i in range(len(expected))]
        for i, t in enumerate(ids):
            addr, codes = race.project(ids[:i], [t, 2])
            assert codes[1] is None
            if codes[0] is not None:
                a = canonical(tok, tok.decode(ids[:i], skip_special_tokens=False))
                b = canonical(tok, tok.decode(ids[:i+1], skip_special_tokens=False))
                assert b[:len(a)+1] == a+[codes[0]]
                assert addr == row(a)
