"""The prompt, projection, and final decision work without model downloads."""
from types import SimpleNamespace
import re

import numpy as np
import pytest

from wassermark.live_ar import prompt
from wassermark.live_mark import MarkError
from wassermark.projected_race import ProjectedRace, compete, next_codes
from wassermark.wordcode import ALPHA, Prose, WordCode, example, lexical_text


class Letters:
    def encode(self, text, **_):
        return SimpleNamespace(ids=[ord(c) for c in text])

    def decode(self, ids, **_):
        return ''.join(chr(i) for i in ids)


def demo():
    p = Prose.__new__(Prose)
    p.code = WordCode(b'editorial', 1804)
    p.data = ProjectedRace(Letters(), bytes(32))
    p.presence = ProjectedRace(Letters(), bytes(range(32)))
    return p


def test_retype():
    text = 'Лёд — это ВОДА! Солнце,   a red fox   sees a rabbit.'
    typed = 'лед это вода солнце a red fox sees a rabbit'
    assert lexical_text(text) == typed
    for bit in (None, 0, 1):
        p = demo().reader(bit)
        assert p.detect(text) == p.detect(typed)
        assert p.ids(text) == list(map(ord, typed))
    assert next_codes(demo().data, [ord('a')], list(map(ord,'!bB'))) == (1, [None, ord('b'), ord('b')])


@pytest.mark.parametrize('number', [None, 0, 1, 15])
def test_edited_text_has_exactly_the_proposed_message(number):
    p = demo()
    raw, _ = example()
    out, _ = p.embed(raw, number)
    detected = p.detect(out)
    assert detected['detected'] and detected['number'] == number
    assert detected == p.detect(lexical_text(out).upper())
    assert detected['rule'] == 'phrases'
    assert not re.search(r'[^а-яА-ЯёЁ .,]', out)
    assert detected['nominal'] == ALPHA


def test_only_does_not_accept_an_existing_number():
    p = demo()
    out, _ = p.embed(example()[0], 1)
    # "Only" may rewrite, but must never deliver a previous or incidental bit.
    try:
        rewritten, decoded = p.embed(out, None, allow_unmodified=True)
    except MarkError:
        return
    assert rewritten != out and decoded['number'] is None


@pytest.mark.parametrize('bit', [None, 0, 1])
def test_independent_unsigned_marker_and_binary_payload(bit):
    p = demo()
    r = p.reader(bit)
    assert r is (p.presence if bit is None else p.data)
    # Synthetic text from a deliberately broad uniform vocabulary.
    text = ''
    for i in range(25):
        if i:
            text+=' '
        for _ in range(4):
            pick = min if bit == 0 else max
            text += pick('abcdefghijklmnop', key=lambda a:r.uniform(len(text), ord(a)))
    d = p.detect(text)
    assert d['rule'] == ('presence' if bit is None else 'binary')
    assert d['detected'] and d['number'] == bit
    assert ALPHA <= d['p'] <= .01
    assert p.detect('  '.join(text.upper().split()) + '!') == d
    assert not p.detect(' '.join(text.split()[:7]))['detected']


@pytest.mark.parametrize('bit', [None, 0, 1])
def test_grouped_race_preserves_relative_mass_and_ineligible_steps(bit):
    rng = np.random.default_rng(2831)
    r = ProjectedRace(Letters(), bytes(32))
    used = set()
    prob = np.array([.05,.25,.3,.4])
    codes = [13,13,70,None]
    generated = []
    for i in range(5000):
        j, win = compete(prob,codes,i,bit,r,used,rng)
        assert win == codes[j]
        assert (i in used) == (j != 3)
        if i in used:
            assert compete(prob,codes,i,bit,r,used,rng)[1] is None
        generated.append(j)
    np.testing.assert_allclose(np.bincount(generated)/len(generated),prob,atol=.024,rtol=0)


def test_same_class_has_no_effect_and_no_row_consumed():
    used=set()
    _, winner=compete([.4,.6],[3,3],0,None,demo().presence,used,np.random.default_rng(12))
    assert winner is None and not used


def test_no_length_controls_or_previous_messages_to_sign():
    pytest.importorskip('fastapi')
    from wassermark.live import Chat, check
    assert set(Chat.model_fields) == {'channel','number','model','messages','as_list'}
    for model in ['ar4','ar','fast']:
        settings = Chat(model=model,channel='words',messages=[dict(role='user',content='Ответь кратко')])
        check(settings)
        assert settings.number is None
        for bad in (2,15):
            with pytest.raises(MarkError):
                check(settings.model_copy(update=dict(number=bad)))


@pytest.mark.parametrize('q,k', [('Почему лёд плавает?', 'шести-девяти'),('Why does ice float?', 'six to nine')])
def test_long_prompt_and_list_are_separate(q,k):
    msg = [dict(role='user',content=q)]
    answer = prompt(msg,False,instruct=True,length='detailed')
    assert q in answer and k in answer
    assert k not in prompt(msg,True,instruct=True,length='detailed')
    assert k not in prompt(msg,False,instruct=True,length='original')
