"""Non-overlap conventions and integrity of the four paired topics."""
import itertools
from .s60 import repeated, repetition, summary


def test_repeated_disjoint_only():
    for n in range(9):
        for text in itertools.product('ab', repeat=n):
            for k in range(1, n+2):
                direct = [i for i in range(n-k+1)
                          if any(text[j:j+k] == text[i:i+k] for j in range(i-k+1))]
                assert direct == repeated(text, k)


def test_overlaps_and_reference():
    text = 'AB b C. d ab b c d! aB b C D'
    res = repetition(text,'ab b c d')
    assert (res['repeat4'], res['covered4'], res['repeat4_from_ref']) == (5,8,2)
    assert (res['longest'], res['repeat8']) == (4,0)
    assert repetition('a a a a a a', '')['longest'] == 3
    assert repetition('a a a a a a', '')['doubled'] == 5
    assert not repetition('', '')['repeat4']


def test_gate_complete():
    d = summary()
    assert len(d['raw']) == 32
    assert len(d['groups']) == 8
    for g in d['groups'].values():
        assert 4 == g['n']
        assert 0 <= g['full'] <= min(g['S'], g['T'])
        assert g['cert'] <= g['read']
    for compares in d['cross'].values():
        for paired in compares.values():
            assert sorted(itertools.chain(*paired.values())) == [1,2,3,4]
