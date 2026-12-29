"""One real word edit at every position, including newly masked bridges."""
from itertools import product

import numpy as np

from research.word_pivots.batch import ALPHAS, Matrix, required
from wassermark.lexical_pivot import M, Edge, WEIGHTS
from wassermark.word_tracks import cutoffs
from .replay import Filtered


def edges(seq):
    return [Edge((a,ord(b)),(ord(b),)) for a,b in zip(seq,seq[1:])]


def test_score_bound_including_bridges_and_new_collisions():
    rng = np.random.default_rng(535302)
    repeats = 50
    alphabet = "abcd"
    raw = {(p,(ord(q),)):rng.integers(M,size=repeats,dtype=np.int64)
           for p,q in product(alphabet,repeat=2)}
    for t in raw:
        raw[t][5:15] = M-1
    pts = {k:np.searchsorted(cutoffs(3),v,side="right") for k,v in raw.items()}
    for doc in ("abcadcba","abcdabdabc","ababababab","abbbaaaaaa"):
        for skip in [set(),{("a",ord("c")),("b",ord("a"))},
                     {(p,ord(q)) for p,q in product(alphabet,repeat=2)}]:
            tab = Filtered(list(doc),edges(doc),raw.get,skip)
            report = tab.report(ALPHAS,repeats)
            if not skip:
                check = Matrix(list(doc),edges(doc),WEIGHTS["H"],raw.get).evaluate(repeats)
                assert np.array_equal(report,check)
            def passed(s):
                items = {e.group for e in edges(s)}-skip
                total = sum((pts[p,(t,)] for p,t in items),np.zeros(repeats,dtype=np.int64))
                return np.asarray([(total>=required(len(items),a))&(len(s)>=8) for a in ALPHAS])
            clean = passed(doc)
            assert np.array_equal(clean,report[:,0])
            deleted = clean.copy()
            for i in range(len(doc)):
                deleted &= passed(doc[:i]+doc[i+1:])
                for c in alphabet:
                    assert np.all(~report[:,2] | passed(doc[:i]+c+doc[i+1:]))
                    assert np.all(~report[:,3] | passed(doc[:i]+c+doc[i:]))
            assert np.array_equal(deleted,report[:,1])
            for c in alphabet:
                assert np.all(~report[:,3] | passed(doc+c))
            assert np.array_equal(report[:,-1],report[:,:-1].all(axis=1))
