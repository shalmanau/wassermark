from itertools import product
from math import comb

import pytest

from wassermark.sentence_payload import SentencePayload, WIDTHS, segments, _mul
from wassermark.word_payload import Pair


def test_segment_projection():
    assert segments(" Тест? Как, 4.3 и 42… Вперёд!! .. ABC.") == (
        ["тест"], ["как", "и"], ["вперед"], ["abc"])
    assert segments("abc foo.bar 4.5 foo! 919") == (["abc", "foo"], ["bar", "foo"])
    assert segments("123 !") == ()


def test_field_and_projection():
    for a in range(1,32):
        assert len({_mul(a,b) for b in range(32)}) == 32
    codec = SentencePayload(bytes(38))
    for j in (0, 7, 39):
        for x,y in product(range(32),repeat=2):
            assert codec.column(j,x^y) == codec.column(j,x) ^ codec.column(j,y)
    assert codec.column(32,18) == codec.column(0,18)
    assert codec.observation(codec.symbols("Hello there. I see you!")) == codec.vector(
        "Hello there? I see you.")
    assert not codec.decode("too short").detected


@pytest.mark.parametrize("profile", WIDTHS)
def test_sentence_reader(profile):
    mode, alpha = profile
    codec = SentencePayload(bytes(range(38)), protection=mode, alpha=alpha)
    vol = sum(comb(32,j)*31**j for j in range(codec.t+1))
    assert codec.false_alarm == vol * (257/2**codec.short + 65536/2**codec.long) <= alpha
    errors = [0, codec.column(0,19), codec.column(31,27)]
    if codec.t == 2:
        errors += [codec.column(31,16)^codec.column(17,29)]
    for b,v in [(0,None),(8,0),(8,255),(16,0),(16,65535)]:
        target,width = codec.center(v,b)
        target |= (1<<codec.long)-(1<<width)
        for e in errors:
            result = codec.read_vector(target^e)
            assert result.detected and (result.bits,result.value)==(b,v)
    for s in (-1, 1<<codec.header):
        with pytest.raises(ValueError):
            codec.error(s)


@pytest.mark.parametrize("mode", ["one", "two"])
def test_edit_any_sentence(mode):
    codec = SentencePayload(b"c"*38, protection=mode)
    # Artificial words make the test independent of the study corpus.
    parts = [[Pair(w+c+"a", w+c+"b") for c in "abcdefghij"] + ["end."]
             for w in "abcdefghijklmnopqrstuvwxyz"]
    prepared = codec.prepare(parts)
    assert prepared.rank(16) == codec.long
    for b,v in [(0,None),(8,1),(16,1),(16,65535)]:
        answer = prepared.encode(v,bits=b)
        for i in range(len(parts)):
            groups=answer.text.split(". ")
            groups[i]="A new sentence with a different number of words"
            if mode=="two":
                groups[i-1]="Другой язык"
            result = codec.decode("! ".join(groups))
            assert result.detected and (result.bits,result.value)==(b,v)


def test_invalid_boundaries_and_empty():
    c=SentencePayload(b"e"*38)
    for parts in ([], [[]], [["."],["abc"]], [[Pair("foo","bar.")]], [["yes." ,"no!"]],
                  [["no"],["yes"]], [["First. Middle."]]):
        with pytest.raises(ValueError):
            c.prepare(parts)
    a=c.prepare([[Pair("hello", "goodbye"), "world."], ["Second phrase."]])
    for mask in range(4):
        assert c.vector(a.render(mask)) == a.start ^ (a.columns[0] if mask&1 else 0)
    with pytest.raises(TypeError):
        c.prepare(["bad input"])
    with pytest.raises(ValueError):
        c.column(1,-1)
    with pytest.raises(ValueError):
        c.read_vector(1<<c.long)


@pytest.mark.parametrize("profile", WIDTHS)
def test_supported_positions(profile):
    from wassermark.sentence_payload import AlignedSentencePayload
    mode, alpha = profile
    codec = AlignedSentencePayload(bytes(range(38)), protection=mode, alpha=alpha)
    assert not codec.supports(1) and codec.size(1)==0
    assert codec.supports(21)
    assert codec.size(32)==codec.size(48)==codec.false_alarm
    assert codec.size(21)<codec.false_alarm
    x,_=codec.center(42,8)
    for i in range(32):
        m=codec.aligned(x^codec.column(i,1),21)
        assert m.detected == (i<21)
        if codec.t == 2:
            m=codec.aligned(x^codec.column(i,1)^codec.column(7,3),21)
            assert m.detected == (i<21)
    assert codec.prepare([["One short sentence with more than eight different words."]]).solve() is None
    assert codec.decode("Алый зелёный жёлтый оранжевый красный синий голубой белый.").reason == "rank"
    for j in range(32):
        assert codec.ranks[j] <= min(codec.long,5*j)
