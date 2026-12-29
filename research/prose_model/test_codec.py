from itertools import product

import pytest

from wassermark.wordcode import words
from research.prose_model.codec import Codec, NOMINAL, SIZE, code, counts, match, prepare, unpack
from research.prose_model.syntax import alternatives, distance


def options(*strings):
    return [dict(text=t,cost=distance(words(strings[0]),words(t))) for t in strings]


def test_symbols_and_nominal():
    assert NOMINAL<.001
    for v in range(65793):
        assert code(*unpack(v))==v
    assert unpack(65793) is None
    assert unpack(SIZE-1) is None
    assert code(16,0x6875)!=code(8,0x75)
    for bits,value in [(16,65536),(0,0),(8,False),(8,-1),(7,45)]:
        with pytest.raises(ValueError):
            code(bits,value)


@pytest.mark.parametrize("mode",["pair","single"])
def test_match_against_all_choices(mode):
    rows=[options("Сначала я рисовал дома.","Я сначала рисовал дома."),
          options("Вечером я читал.","Я вечером читал.","Потом я сел и читал."),
          options("Я лёг спать.","Я решил лечь спать.")]
    strings=[(" ".join(v["text"] for v in combo),sum(v["cost"] for v in combo))
             for combo in product(*rows)]
    for budget in (0,1,2,4,8):
        assert counts(rows,budget)==sum(d<=budget for _,d in strings)
        for text,d in strings:
            initial=Codec(bytes(32),mode)
            shift=initial.fragment(words(text))^code(16,0x6875)
            c=Codec(shift.to_bytes(4,"little")+bytes(28),mode)
            expected=min((n for y,n in strings if n<=budget and c.detect(y)==(16,0x6875)),default=None)
            out=match(c,rows,prepare(c,rows,budget),budget,16,0x6875)
            assert (out["distance"] if out else None)==expected
            assert c.detect(text.replace(".","").upper())==(16,0x6875)


def test_invalid_anchors():
    with pytest.raises(ValueError):
        prepare(Codec(bytes(32)),[options("Я работаю в школе.","Я преподаю.")],10)


def test_lexical_controls():
    c=Codec(bytes(32),"single")
    a,b=words("Я утром читаю."),words("Утром я читаю.")
    assert c.fragment(a)==c.fragment(b)
    c=Codec(bytes(32),"pair")
    assert c.fragment(a)!=c.fragment(b)


def test_syntax_does_not_infer_subject():
    pytest.importorskip("pymorphy3")
    for x in ("В 2019 году работал в городе.", "В школе я не играл в шахматы.",
              "Утром я читал, а она рисовала.", "Я умел читать, но не любил писать."):
        variants=alternatives(x)
        assert len(variants)==1 and variants[0].text==x
    expanded=[v.text for v in alternatives("В 2019 году я окончил школу и уехал в город.") if v.expanded]
    assert expanded and all("том же году" in s for s in expanded)
