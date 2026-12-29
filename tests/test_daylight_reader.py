"""Public topic checks, support conflicts and backwards-compatible independent key material."""
import pytest

from wassermark import cities,event_extra
from wassermark.daylight_reader import (
    DaylightKey,DaylightReader,DaylightCosts,daylight,words,cues,FORMAT)
from wassermark.event_reader import UniversalKey,event_request


def test_private_formats():
    key=DaylightKey.fresh()
    raw=key.to_bytes()
    assert DaylightKey.from_bytes(raw)==key
    assert 'cities=' not in repr(key)
    assert 'order=' not in repr(key.cities)
    with pytest.raises(ValueError):
        DaylightKey.demo(2).to_bytes()
    for bad in (b'',raw[:100],raw[:-1],raw+b'0',FORMAT+bytes(4)+raw[len(FORMAT)+4:]):
        with pytest.raises(ValueError):
            DaylightKey.from_bytes(bad)
    with pytest.raises(ValueError):
        DaylightReader(None,UniversalKey.demo(1))


def test_lexical_non_overlap_and_distance():
    words_in_geo=set(cities.vocabulary()[1])
    assert not cues() & words_in_geo
    assert not cues() & set(event_extra.aliases())
    all_rows=tuple((j,j,j) for j in range(event_extra.Q))+((None,None,None),)
    for lang in ('en','ru'):
        assert not cues() & words(event_extra.render(all_rows,lang))
    for lang in cities.LANGS:
        t=cities.render((0,1,48,49),lang)
        assert len(cues() & words(t))>=3
        assert cities.extract(t)=={0,1,48,49}


def test_preempting_event_would_break_its_guarantee():
    text=event_extra.render(((3,0,None),(91,159,30)),"en")
    fee=cities.public(cities.extract(text))[2]
    assert event_request(text)[2].events+fee>.001
    assert daylight(text) is None
    assert daylight("Sun sun SUN "+text) is None
    assert daylight("Sun June "+text) is not None


@pytest.mark.parametrize('bits,value',[(0,None),(8,0),(8,255),(16,0),(16,2026),(16,65535)])
def test_display_modes_after_one_name_change(bits,value):
    r=DaylightReader(None,DaylightKey.demo(2039))
    ids=r.cities.encode(bits,value)
    for lang in cities.LANGS:
        body=r.cities.write(bits,value,lang=lang)
        for i in ids:
            word=cities.vocabulary()[0][i]['names'][cities.LANGS.index(lang)]
            edited=body.replace(word,"Emma",1)
            scores=r.evaluate(edited)
            assert isinstance(scores.costs,DaylightCosts)
            a=scores.decide(.001)
            assert a==scores.decide(.01)
            assert (a.detected,a.bits,a.value,a.channels)==(True,bits,value,("daylight",))


def test_unmarked_eligible_input_cannot_fall_back():
    r=DaylightReader(None,DaylightKey.demo(2039))
    occupied=r.cities.encode()
    ids=[next(x for x in options if x not in occupied)
         for options in (range(10),range(11,21),range(48,58),range(60,70))]
    text=cities.render(ids,"ru")
    assert daylight(text) and not r.detect(text).detected


def test_reserve_three_lost_cities_and_cues():
    from wassermark.daylight_reader import CautiousReader,reserve_request
    r=CautiousReader(None,DaylightKey.demo(634617))
    for lang in cities.LANGS:
        t=r.cities.write(16,56000,lang=lang)
        ids=r.cities.encode(16,56000)
        for i in ids[:3]:
            t=t.replace(cities.vocabulary()[0][i]['names'][cities.LANGS.index(lang)],'town')
        assert daylight(t) is None
        assert reserve_request(t)==(frozenset(ids[-1:]),0.)
        assert not r.detect(t,alpha=.01).detected
        assert reserve_request("daylight hours "+cities.vocabulary()[0][ids[-1]]['names'][0]) is None


def test_reserve_does_not_change_successful_reading():
    from wassermark.daylight_reader import CautiousReader
    key=DaylightKey.demo(634617)
    basic=DaylightReader(None,key)
    strict=CautiousReader(None,key)
    for t in (strict.cities.write(),strict.cities.write(16,56000),strict.events.write(b"eight!!!")):
        assert strict.detect(t)==basic.detect(t)
        assert strict.detect(t).detected
