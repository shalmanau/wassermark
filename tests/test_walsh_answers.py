"""Known, width-blind and fully blind retrieval require separate denominators."""
from __future__ import annotations

import pytest

pytest.importorskip('torch')
from research.walsh_clock.answers import (ALPHAS, Decision, candidate, gates, marked_summary,
                                           plain_summary, tally, VIEWS)
from wassermark.walsh_clock import Decoding


def attempts(*, local, opposite=1., wrong=47):
    return {('local', 8):Decoding(47, local, 1, 200, 200),
            ('local', 16):Decoding(81, 1., 1, 200, 200),
            ('clock', 8):Decoding(wrong, opposite, 1, 200, 144),
            ('clock', 16):Decoding(4094, 1., 1, 200, 144)}


def test_blind_penalties_separate_signal_and_accuracy():
    a = attempts(local=.003, opposite=.0015)
    width = candidate(a, 'local', 8, 'width')
    auto = candidate(a, 'local', 8, 'auto')
    declared = candidate(a, 'local', 8, 'declared')
    assert width.tag == declared.tag == ('local', 8, 47)
    assert width.p == pytest.approx(.006)
    assert declared.p == pytest.approx(.003)
    assert auto.tag == ('clock', 8, 47) and auto.p == pytest.approx(.006)
    item = {'target':('local', 8, 47), 'auto':auto, 'original':{'auto':declared}}
    result = tally([item], 'auto')
    assert result['value_exact'] == 1 and result['exact'] == 0
    assert result['0.01']['retained'] == 0 and result['0.01']['wrong'] == 1
    assert result['0.001']['refused'] == 1


def test_tallies_all_forced_edits_and_refusals():
    observations = []
    for i in range(6):
        clean = attempts(local=.0001 if i < 4 else .6)
        trials = {'clean':clean, 'typed':clean}
        for action in VIEWS[2:]:
            for j in range(5):
                trials[action+'_'+str(j)] = attempts(local=.0001 if j < 3 else .6)
        observations.append(dict(target=('local', 8, 47), candidates=trials))
    known = marked_summary(observations)
    assert known['declared']['clean']['correct_bits'] == 6*8
    for alpha in ALPHAS:
        m = known['auto']['forced'][str(alpha)]
        assert m['accepted'] == m['exact'] == 18
        assert m['started'] == 20 and m['retained'] == 12
    negative = plain_summary(observations)
    assert negative['auto']['forced']['false_positive']['0.01'] == 18
    quality = {'answer':5, 'complete':6}
    bundle = {'plain':{'quality':quality}, 'local8':{'quality':quality, 'metrics':known}}
    assert gates(bundle, 'local8')['passed']
    known['auto']['forced']['0.01']['wrong'] = 2
    assert not gates(bundle, 'local8')['passed']
