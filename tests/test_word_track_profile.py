from itertools import product
import os
from pathlib import Path

import numpy as np
import pytest

from wassermark.word_tracks import TrackReader
from wassermark.word_track_race import TrackRace
from wassermark.word_track_profile import KINDS, PROBES, Site, profile
from wassermark.wordcode import words


@pytest.fixture(scope="module")
def race():
    name = os.environ.get("WM_TOKENIZER")
    if not name or not Path(name).exists():
        pytest.skip("Set WM_TOKENIZER to the pinned Qwen vocabulary")
    from wassermark.prose_generate import vocabulary
    return TrackRace(vocabulary(name), np.random.default_rng([8, 636889]).bytes(32))


def test_states():
    assert Site(0, .001, .01).state(.01) == "protected"
    assert Site(0, .001, .01).state(.001) == "unknown"
    assert Site(0, .0011, .01).state(.001) == "failure"
    with pytest.raises(ValueError):
        Site(0, .001, .01).state(0.)


def brute(reader, seq, kind, i, probes):
    if kind == "deletion":
        yield reader.detect(" ".join(seq[:i] + seq[i+1:]))
        return
    for word in probes:
        edited = seq[:i] + [word] + seq[i + (kind == "substitution"):]
        yield reader.detect(" ".join(edited))


@pytest.mark.parametrize("mode,scale", list(product(("rim1", "rim3", "first1", "first3"), (1, 3))))
def test_profile_by_direct_retokenization(race, mode, scale):
    reader = TrackReader(race, mode=mode, scale=scale)
    examples = ("", "Hello", "мы шли по полю а поле было",
                "a an a the a an a a",
                "мы шли по полю а поле было в тумане",
                "myЁЖ cosmic космонавт на Moon энциклопедия ананасы a и а алфавит")
    for i, text in enumerate(examples):
        seq = words(text)
        extra = ("переподписывание", "a" * 23) if i == 4 else ()
        probes = set((*seq, *PROBES, *extra))
        q = profile(reader, text, extra=extra, verify=True)
        old = reader.certify(text)
        assert q.count == len(seq)
        assert q.clean == reader.detect(text) == old.clean
        assert q.clean <= q.lower <= q.upper <= old.worst
        for kind in KINDS:
            sites = getattr(q, kind)
            assert len(sites) == len(seq) + (kind == "insertion")
            assert q.interval(kind)[1] <= getattr(old, kind)
            for index, site in enumerate(sites):
                assert site.index == index
                expected = max(q.clean, *brute(reader, seq, kind, index, probes))
                assert expected == site.lower <= site.upper
                if kind == "deletion" or index == 0:
                    assert site.lower == site.upper


def test_long_and_mixed(race):
    reader = TrackReader(race)
    text = "ЛЁД-лёд, рядом со льдом. Snow снег лёдAB air and"
    a = profile(reader, text)
    b = profile(reader, text, extra=("переподписывание" * 2048, "clock" * 4096), verify=True)
    for kind in KINDS:
        for x, y in zip(getattr(a, kind), getattr(b, kind), strict=True):
            assert x.upper == y.upper and x.lower <= y.lower
    assert a == profile(reader, " ".join(words(text)))
    with pytest.raises(ValueError):
        profile(reader, text, extra=[""])
    with pytest.raises(ValueError):
        profile(reader, text, extra=["аb"])
    with pytest.raises(ValueError):
        b.interval("removed")
