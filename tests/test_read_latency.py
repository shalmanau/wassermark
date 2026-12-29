import pytest

from research.read_latency.trial import previous
from wassermark import cities
from wassermark import daylight_reader as dr


@pytest.mark.parametrize("text", ["", "Summer", "SUN sun.", "ÄQUATOR AQUATOR", "ПОЛУШАРИЕ полушарие"])
def test_unrelated_text_does_not_load_city_database(text, monkeypatch):
    def fail():
        raise AssertionError("City aliases were accessed unnecessarily")
    monkeypatch.setattr(dr, "cues", fail)
    assert dr.daylight(text) is None
    assert dr.reserve_request(text) is None


def test_public_filter_respects_reserved_and_validated_branches(monkeypatch):
    text = " ".join(w for w in dr.words(cities.render((0, 1, 48, 49), "ru"))
                    if w in cities.vocabulary()[1])
    cues = sorted(dr.cues())
    assert len(cues) >= 9
    for n in (1, 2, 7, 8, 9):
        query = text + " " + " ".join(cues[:n])
        for reserve in (False, True):
            assert dr._request(query, reserve=reserve) == previous(query, reserve=reserve)
    # A future dictionary revision could exclude one of two preliminary cues.
    query = text + " " + " ".join(cues[:2])
    assert dr.daylight(query) is not None
    monkeypatch.setattr(dr, "cues", lambda: frozenset(cues[1:]))
    assert dr.daylight(query) is None
    assert dr.reserve_request(query) is None
