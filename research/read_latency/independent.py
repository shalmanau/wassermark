"""Independent S42 gate checks. Run with python -m research.read_latency.independent."""
from itertools import combinations_with_replacement
from math import nextafter, inf

from wassermark import daylight_reader as m


def previous(text, reserve):
    """Previous decision path, without the new upper bound on cue count."""
    if not isinstance(text, str):
        raise TypeError("Provide plain text")
    vocabulary = m.words(text)
    count = len(m.cues() & vocabulary)
    if count < 2:
        return None
    lookup = m.c.vocabulary()[1]
    places = frozenset(lookup[s] for s in vocabulary if s in lookup)
    req = m.c.public(places)
    if req is not None and nextafter(req[2], inf) <= m.LIMIT:
        return places, req[2]
    if reserve and count >= 8 and places:
        return places, 0.
    return None


def inputs():
    for a, b in combinations_with_replacement(sorted(m._CANDIDATES), 2):
        for suffix in ("sao Paulo New York London Paris Tokyo", "LONDON"):
            yield " ".join((a, b.upper(), suffix))
    for n in (1, 2, 7, 8, 9):
        for suffix in ("", "London", "Sao Paulo Tokyo Madrid Sydney",
                       "Moscow London Johannesburg Sydney Buenos Aires"):
            yield " ".join(sorted(m.cues())[:n]) + " " + suffix


def check():
    m.cues.cache_clear()
    for text in ("", "sun SUN SuN", "ÄQUATOR AQUATOR", "ПОЛУШАРИЕ полушарие",
                 "Москва Лондон Париж все"):
        assert m.reserve_request(text) is None
    assert m.cues.cache_info().misses == 0
    assert m._CANDIDATES == m.words(m._CUES)
    assert m.cues() <= m._CANDIDATES
    print("candidate", len(m._CANDIDATES), "retained", len(m.cues()))
    total = nonempty = 0
    for text in inputs():
        for reserve in (False, True):
            new = m._request(text, reserve=reserve)
            assert new == previous(text, reserve), (text, reserve)
            nonempty += new is not None
            total += 1
    print("matched", total, "nonempty", nonempty)
    # The gate is tested with actual supported cities in each table and language.
    positive = 0
    for start, (north, *_) in zip(m.c.OFFSETS, m.c.TABLES, strict=True):
        cities = (start, start + 1, start + north, start + north + 1)
        for lang in m.c.LANGS:
            text = m.c.render(cities, lang)
            for reserve in (False, True):
                result = m._request(text, reserve=reserve)
                assert result == previous(text, reserve)
                assert result is not None and result[0] == frozenset(cities) and result[1] > 0
                positive += 1
    print("matched positive requests", positive)


if __name__ == "__main__":
    check()
