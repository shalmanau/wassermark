from types import SimpleNamespace
import pytest

from wassermark.combined import (CombinedKey, CombinedReader, Hit, Costs, Scores, LIMIT, allocate,
                                 list_form, write_order)
from wassermark.paired_examples import P,L,select
from wassermark.sentence_bytes import SentenceBytes
from wassermark.wide_list import exact_p
from research.paired_examples.workload import script


class Toy:
    def encode(self, text, *, add_special_tokens):
        assert not add_special_tokens
        return SimpleNamespace(ids=[ord(c) for c in text])


def test_serialization_and_malformed_keys():
    k = CombinedKey.fresh()
    assert k == CombinedKey.from_bytes(k.to_bytes())
    assert k != CombinedKey.fresh()
    assert k.prose.hex() not in repr(k)
    with pytest.raises(ValueError):
        CombinedKey.from_bytes(k.to_bytes()[:-1])
    with pytest.raises(ValueError):
        CombinedKey.demo(2).to_bytes()
    with pytest.raises(ValueError):
        CombinedKey.demo(-1)


def test_allocations_have_one_bound():
    s = SentenceBytes(bytes(44))
    for n in (0,10,11,12,13,14,24):
        for m in range(0,34):
            for count in (0,1,6,8,9,16):
                rows = [{i:5 for i in range(count)},{},{}]
                cost = allocate(rows,n,s.fee(m) if m >= 5 else 0)
                assert 0 <= cost.total <= LIMIT
                if count <= 8:
                    assert cost.examples >= count*L/P
                else:
                    assert cost.examples == 0
    assert allocate([{i:6 if i==0 else 5 for i in range(10)},{},{}],0,0.).examples >= L/P
    assert allocate([None, {}, {}],0,0.).total == 0.
    assert allocate([{}, {}, {}],13,0.).order >= exact_p(13,bits=8)
    assert allocate([{}, {}, {}],13,0.).order < exact_p(13,bits=16)


def test_structural_conflict_and_thresholds():
    a = Costs(.0002, .0001, .0003)
    q = Hit("examples",16,1,.00012)
    z = Hit("prose",8,0,.0007)
    scores = Scores(a,(q,),z)
    assert scores.decide().detected and scores.decide().bits == 16
    assert scores.decide(.01).reason == "conflict"
    assert scores.decide(.001,rule="any").reason == "conflict"
    assert Scores(a,(),z).decide().reason == "outside"
    assert Scores(a,(),z).decide(.01).detected
    assert Scores(a,(),z).decide(.001,rule="equal").reason == "outside"
    with pytest.raises(ValueError):
        scores.decide(.05)
    with pytest.raises(ValueError):
        scores.decide(.01, rule='guess')


def test_numbers_survive_normalization_and_list_is_blind():
    k = CombinedKey.demo(2039)
    reader = CombinedReader(Toy(),k)
    rows = ["Фраза "+chr(1072+i)+"." for i in range(14)]
    marked = write_order(k,rows,bits=16,value=0)
    assert sorted(marked)==sorted(rows)
    text = "\n".join(f"{i+1}) {x.upper()}" for i,x in enumerate(marked))
    assert list_form(text) == list_form("\n".join(marked))
    assert reader.detect(text).value == 0
    assert not list_form("\n".join(rows + [rows[-1]]))
    with pytest.raises(ValueError):
        write_order(k, rows+[rows[-1]])
    with pytest.raises(ValueError):
        write_order(k, rows+["\n"])
    for d in range(3):
        story = script(d,select(d,k.examples,16,2026))
        found = reader.detect(story)
        assert found.detected and found.value == 2026 and "examples" in found.channels


def test_short_plain_text():
    reader = CombinedReader(Toy(),CombinedKey.demo(3611))
    assert not reader.detect("").detected
    assert not reader.detect("One word").detected
    assert reader.evaluate("One word").costs.total == 0.
