import pytest
from wassermark import cities as c,solar


def test_long_and_short_days():
    n,s=solar.hours(50,6),solar.hours(50,12)
    assert 16<n<17 and 7<s<9
    assert n==solar.hours(-50,12) and s==solar.hours(-50,6)
    assert solar.hours(0,6)==solar.hours(0,12)
    for lat,date in [(85,6),(23,3),(float('nan'),12)]:
        with pytest.raises(ValueError):
            solar.hours(lat,date)


def test_examples_work_without_numbers():
    from wassermark.daylight_reader import CautiousReader,DaylightKey
    r=CautiousReader(None,DaylightKey.demo(2039))
    ids=r.cities.encode(16,2026)
    for month in (6,12):
        text=solar.example(ids,month)
        hit=r.detect(text)
        assert (hit.detected,hit.bits,hit.value)==(True,16,2026)
        assert r.detect(' '.join(c.TOKENS.findall(text)))==hit
    for bad in [ids[:3],ids[::-1],ids[:3]+ids[:1],ids[:3]+(c.COUNT,)]:
        with pytest.raises(ValueError):
            solar.example(bad,12)
