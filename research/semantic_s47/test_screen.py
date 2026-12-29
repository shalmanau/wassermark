from itertools import product
from math import comb, isclose

from research.semantic_s47.screen import bsc, bec, limited, eligible, parse


def test_independent_explicit_errors():
    for m in range(8):
        for eps in (0., .1, .5):
            masses = sorted((eps**sum(z)*(1-eps)**(m-sum(z))
                             for z in product((0, 1), repeat=m)), reverse=True)
            for a in (.001, .01, .5, 1.):
                r = a * 2**m
                expected = sum(min(1., max(0., r-i))*p for i, p in enumerate(masses))
                assert isclose(expected, bsc(m, a, eps))
                erasures = sum(eps**(m-sum(z)) * (1-eps)**sum(z) * min(1., a*2**sum(z))
                              for z in product((0, 1), repeat=m))
                assert isclose(erasures, bec(m, a, eps))
                assert isclose(limited(m, a, m), bsc(m, a, 0.))
                assert isclose(limited(m, a, 2), min(1., a * (1 + m + comb(m, 2))))


def test_root_and_positions():
    ud = """1 When when SCONJ _ _ 3 mark _ _
2 rain rain NOUN _ _ 3 nsubj _ _
3 falls fall VERB _ _ 7 advcl _ _
4 , , PUNCT _ _ 7 punct _ _
5 the the DET _ _ 6 det _ _
6 reservoir reservoir NOUN _ _ 7 nsubj _ _
7 fills fill VERB _ _ 0 root _ _
8 . . PUNCT _ _ 7 punct _ _
""".replace(" ", "\t")
    assert [eligible(s) for s in parse(ud+"\n"+ud)] == [(True, ("advcl", 0, "when"))]*2
    assert [eligible(s) for s in parse(ud.replace("when", "wherever"))] == [(True, None)]
