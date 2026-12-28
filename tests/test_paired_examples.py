import pytest

from wassermark.paired_examples import (P, DOMAINS, L, Affine, key, payload, rank, slot, unrank,
                                         select, assess, possible, read, candidates, group)
from research.paired_examples.screen import render


def test_key_inversion():
    for mapping in key(633):
        for code in (0,1,7,256,257,3000,L-1):
            r = mapping.index(code)
            assert rank(*unrank(r)) == r
            assert mapping.read(r) == code
            assert slot(*payload(code)) == code
    for args in [(0, 0), (1, -3), (P, 5), (1, P), (1.3, 0)]:
        with pytest.raises(ValueError):
            Affine(*args)
    assert rank(*unrank(P-1)) == P-1
    assert rank(*unrank(0)) == 0
    with pytest.raises(ValueError):
        unrank(P)
    with pytest.raises(ValueError):
        rank(7, 7)


@pytest.mark.parametrize("bits,value", [(0,None),(8,0),(8,255),(16,0),(16,65535)])
def test_three_families_six_orders_words_and_units(bits,value):
    field = key(9122187)
    for d,domain in enumerate(DOMAINS):
        positions = select(d,field,bits,value)
        for style in ["clean","ru","order","words"]:
            if style == "words":
                try:
                    import num2words  # noqa: F401
                except ImportError:
                    continue
            text = render(d,positions,style)
            result = read(text,field)
            assert result.detected and (result.bits,result.value)==(bits,value)
            assert result.domain == domain.name
            assert result.p == L/P
        for position in range(6):
            text = render(d,positions,"delete",position)
            result = read(text,field)
            assert result.detected and (result.bits,result.value)==(bits,value)
            assert result.score == 5
            assert not read(text,field,method="Full").detected


def test_multiset_needs_duplicate_facts():
    for d,domain in enumerate(DOMAINS):
        pts = [v for i in [0,1] for v in domain.quantities(i)]
        # First components repeat. One missing component still leaves five facts.
        r = rank(0,1)
        assert possible(pts)[d] == {r:6}
        assert possible(pts[1:])[d] == {r:5}
        assert r not in possible(pts[1:3]+pts[4:])[d]


def test_contamination_and_ambiguity():
    fields = key(6255)
    pts = sum([DOMAINS[0].quantities(i) for i in select(0,fields,8,2)], ())
    for k in range(6):
        result = assess(possible(pts[:k]+pts[k+1:]+(("time",39),)), fields)
        assert not result.detected or result.value == 2 and result.bits == 8
    for n in range(3):
        data = [{},{},{}]
        data[n] = {fields[n].index(0):5,fields[n].index(1):5}
        assert assess(data,fields).reason == "tie"
        data[n] = {fields[n].index(1):6,fields[n].index(2):5}
        assert assess(data,fields).value == 0
        data[n] = {fields[n].index(0):5, **{(fields[n].index(0)+j)%P:5 for j in range(1,9)}}
        assert not assess(data,fields).detected
    assert not assess([None,{},{}],fields).detected


def test_large_selection_stops_before_reading_key():
    domain = DOMAINS[1]
    obs = [v for i in range(20) for v in domain.quantities(i*257)]
    assert candidates(domain,group(domain,obs)) is None
    assert read("Just an answer without any measurements.",key(3)).reason == "missing"


def test_invalid_widths():
    for bits,number in [(0,0), (8,None), (16,-1), (16,65536), (1,1), (True,3), (8,False)]:
        with pytest.raises(ValueError):
            slot(bits,number)
