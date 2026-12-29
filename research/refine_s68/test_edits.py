"""Small exact checks for refined positions, edited words and full overlaps."""
import itertools
from collections import defaultdict

import numpy as np
import pytest

from research.word_pivots.batch import ALPHAS, required
from wassermark.lexical_pivot import level, M
from wassermark.word_tracks import cutoffs
from .edits import (BOS, HOLE, RULE_NAMES, accepted, edits, envelope, feature, floor_for_edit,
                    needed, relabel, render, scorer, triples)
from .graphs import NAMES, Occurrences

ALPHABET = {"a":1, "b":2, "c":1, "d":3, "e":2}
F = {("b", 1), ("a", 2), ("c", 1), ("e", 2), ("a", 3)}
WORDS = ("abcbcbadaceaba", "ebccbcadab", "aaaaabbbabbab", "abcdacac", "bcde" * 4)


def pairs(text):
    return [(v,ALPHABET[v]) for v in text]


def standalone(seq, mode, common):
    answer, sets = set(), defaultdict(dict)
    for i, (w,h) in enumerate(seq):
        if not i:
            continue
        key = seq[i-1][0],h
        if mode == "mask" and key in common:
            continue
        p = None
        if mode == "triple" or (mode not in ("H", "mask") and key in common):
            p = seq[i-2][0] if i >= 2 else BOS
        sets[key][p] = None
    for g,v in sets.items():
        if mode == "first":
            answer.add((g, (next(iter(v)),)))
        elif mode == "max":
            answer.add((g, tuple(v)))
        else:
            answer.update((g, (p,)) for p in v)
    return answer


def independent(seq, mode, common, cells):
    total = 0
    addresses = standalone(seq,mode,common)
    for (a,h),context in addresses:
        best = max(cells[feature(a,h,p or "")] for p in context)
        total += level(int(best), len(context), 1)
    return len(addresses), total


@pytest.mark.parametrize("mode", RULE_NAMES)
def test_all_edits(mode):
    # Work with genuine ties at and just below the exact discrete cutoffs.
    rng = np.random.default_rng(6804)
    table = {feature(a,h,p):rng.integers(M, size=6) for p in (BOS,"",*ALPHABET)
             for a in ALPHABET for h in ALPHABET.values()}
    for value in table.values():
        value[:3] = (0, M-1, cutoffs(3)[45])
    score = scorer(table,6)
    for text in WORDS:
        seq = pairs(text)
        rows, _, _ = render(seq,mode,F)
        total = sum(score(k) for k in rows)
        env = envelope(seq,mode,F,table,6)
        assert np.array_equal(next(iter(env["clean"].values())),total)
        for arm, changed in edits(seq):
            proposals = list(floor_for_edit(mode,rows,total,changed,F,score))
            for z in (list(ALPHABET.items()) if HOLE in changed else [None]):
                actual = [z if x==HOLE else x for x in changed]
                clean, r, _ = render(actual,mode,F)
                assert r == 0
                actual_sum = sum(score(k) for k in clean)
                if z is None:
                    assert len(proposals)==1 and proposals[0][0] == len(clean)
                    assert np.array_equal(proposals[0][1],actual_sum)
                covered = [s <= actual_sum for n,s in proposals if n >= len(clean)]
                assert covered and np.all(np.logical_or.reduce(covered))
                for alpha in ALPHAS:
                    ok = np.logical_and.reduce([s >= required(n,alpha) for n,s in proposals])
                    assert np.all(~ok | (actual_sum >= required(len(clean),alpha)))
        for j in range(6):
            expected = independent(seq,mode,F,{k:v[j] for k,v in table.items()})
            assert expected == (len(rows),total[j])
        conditional = accepted(env,len(seq))
        if len(seq)==8:
            assert not conditional[:,1].any()
        assert np.array_equal(conditional[:,-1],conditional[:,:4].all(1))


def test_independent_incidence():
    docs = list(WORDS) + ["dabcacabdabc", "cabdeaabca"]
    graph = Occurrences([" ".join(s) for s in docs],ALPHABET.__getitem__,F)
    matrices = {key:graph.matrix(key) for key in NAMES}
    kernels = {k:(x@x.T).toarray() for k,x in matrices.items()}
    for mode in ("H","split","triple","mask","first"):
        check = [standalone(pairs(text),mode,F) for text in docs]
        expected = np.asarray([[len(v&w) for w in check] for v in check])
        assert np.array_equal(expected,kernels[mode])
    assert np.all(kernels["max_upper"] <= kernels["H"])
    assert np.all(kernels["first"] <= kernels["max_upper"])
    for i,j in itertools.product(range(len(docs)), repeat=2):
        a,b = [dict(standalone(pairs(docs[k]),"max",F)) for k in (i,j)]
        same = sum(set(a[g]) == set(b[g]) for g in a.keys() & b.keys())
        shared = sum(bool(set(a[g]) & set(b[g])) for g in a.keys() & b.keys())
        assert kernels["max_lower"][i,j] == same
        assert same <= shared <= kernels["max_upper"][i,j]


def test_bos_and_relabel():
    events = [None,("a",(1,)),("a",(2,)),("a",(3,4))]
    assert relabel(events, ["a"], "split", F) == [
        None,("a",(1,)),("# a",(2,)),("a",(3,4))]
    assert relabel(events, ["a","a"], "triple", F)[1] == ("a a",(1,))
    assert relabel(events, ["b","a"], "first", F)[2] == ("b a",(2,))
    assert relabel(events, ["c","a"], "H", F) == events
    with pytest.raises(ValueError):
        relabel(events,["c"],"split",F)


def test_needed():
    for text in WORDS:
        seq=pairs(text)
        for mode in RULE_NAMES:
            selected = needed(seq,mode,F)
            for _,modified in edits(seq):
                visible, _, _ = render(modified,mode,F)
                for a,h,ct in visible:
                    for p in ct:
                        if p != HOLE[0]:
                            assert feature(a,h,p) in selected
