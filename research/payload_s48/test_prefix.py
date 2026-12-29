"""Prefix tests with simultaneous resolution, termination and split UTF-8 bytes."""
from itertools import product

import numpy as np

from research.trace_s49.steps import END
from .code import LAW, W, project, index
from .prefix import (ALPHABET, PROFILES, Reveal, PrefixField, exact_letter, frontier,
                     label, select_position, PrefixSampler)


class ByteTok:
    def __init__(self):
        self.table = [b"", b"A", b" ", " и".encode(), b"amp", b" Tea", b"\xd0", b"\xb2",
                      b"\x80", b"ab", "Ёж!".encode(), b"\n", b"a-b", b"\xef\xbf\xbd"]

    def decode(self, ids, **_):
        return b"".join(self.table[i] for i in ids).decode("utf8", errors="replace")

    def id_to_token(self, i):
        return self.decode([i])


def test_fast_lookahead_equals_definition():
    tok = ByteTok()
    engine = Reveal(tok)
    ids = list(range(len(tok.table))) + [END]
    for prefix in [[], *[list(p) for p in product(ids[:-1], repeat=2)]]:
        choices = engine.candidates(prefix, ids)
        before = tok.decode(prefix)
        for k,r in choices.items():
            n = len(frontier(before,k))
            for col,id_ in enumerate(ids):
                future = frontier(before if id_==END else tok.decode([*prefix,id_]), k,
                                  terminal=(id_==END))
                want = {j:y for j,y in enumerate(future) if j>=n}
                got = {j:ys[col] for j,ys in r.items() if ys[col] is not None}
                assert want == got, (k,prefix,id_,got,want)


def test_one_normalized_slot_change_at_a_time():
    for k in PROFILES:
        f = PrefixField(200, k)
        text = "А б в г д ё! Time travel was invented last Sunday"
        a, rows = f.layout(None,text)
        b, same = f.layout(None,text.replace("ё!","Е!?"))
        assert np.array_equal(a,b) and np.array_equal(rows,same)
        for i in range(len(a)):
            w = text.split()
            w[i] = "Много" * 100
            v,other = f.layout(None," ".join(w))
            assert np.array_equal(rows,other)
            assert all(j==i for j in np.flatnonzero(a!=v))


def test_simultaneous_resolution_by_active_entropy():
    tok = ByteTok()
    ids = [5,3,2]
    choices = Reveal(tok).candidates([1], ids)
    r = choices["P2"]
    assert r == {0:[label("a",2)]*3, 1:[label("tea",2),None,None]}
    p = np.array([.4,.4,.2])
    assert select_position(r,p)[0] == 1
    assert select_position(r,p,{1})[0] == 0
    sampler = PrefixSampler(tok, 281, 8, 0, np.random.default_rng(998))
    out = sampler.draw(p,ids,[1])
    assert out in ids and (0 not in sampler.finished)


def test_letter_margin_by_direct_substitution():
    # A fixed field with a high enough score for the byte, not at every cell.
    f = PrefixField(310, "P1")
    n, m = 15, index(8,0)
    shifts = project(np.array([f.row(j) for j in range(n)]),m)
    options = np.array([[f.base(i,j) for j in range(1,59)] for i in range(n)],np.uint8)
    maximum = W[options ^ shifts[:,None]].argmax(axis=1)
    stream = [ALPHABET[j] for j in maximum]
    s = W[options[np.arange(n),maximum] ^ shifts].sum()
    assert s >= LAW.cutoff(n,8,.01)
    hit,bad = exact_letter(f," ".join(stream))
    assert hit.detected and hit.bits==8 and hit.value==0 and hit.certified and bad is None
    weakened = []
    for i in range(n):
        low = W[options[i]^shifts[i]].argmin()
        stream[i] = ALPHABET[low]
        hit,bad = exact_letter(f," ".join(stream))
        if hit.detected and hit.value==0 and hit.bits==8 and not hit.certified:
            weakened.append(i)
            j,y = hit.witness
            stream[j] = bad
            assert f.layout(None," ".join(stream))[0][j]==y
            other = f.detect(None," ".join(stream))
            assert not other.detected or (other.value,other.bits)!=(0,8)
            break
    assert weakened
