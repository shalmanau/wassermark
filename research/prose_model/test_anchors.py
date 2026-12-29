from itertools import product

import pytest

from research.prose_model.anchors import Reader, TOTAL, decode, parity_count, prepare, select, symbols
from research.prose_model.codec import SIZE
from research.prose_model.test_codec import options
from wassermark.wordcode import words


def test_new_labels_do_not_overlap():
    assert TOTAL/SIZE<.001
    for i in range(TOTAL):
        assert i in symbols(*decode(i))
    assert decode(TOTAL) is None
    assert len(symbols(16,0x6875))==65
    assert len(symbols(16,0x6689))==1


@pytest.mark.parametrize("mode",["pair","single"])
def test_cut_states_match_exhaustively(mode):
    rows=[options("Дом стоял у реки.","У реки стоял дом."),
          options("Я построил дом.","Дом построил я.","Я построил этот дом."),
          options("В окно видно реку.","Реку видно в окно."),
          options("Там живут друзья.","Друзья живут там.")]

    paths=[(" ".join(v["text"] for v in combo),sum(v["cost"] for v in combo))
             for combo in product(*rows)]
    for budget in (0,1,2,4,8):
        def signature(s):
            seq=words(s)
            vals=seq if mode=="single" else list(zip([""]+seq[:-1],seq,strict=True))
            return frozenset(v for v in vals if vals.count(v)%2)
        assert parity_count(rows,budget,mode)==len({signature(s) for s,d in paths if d<=budget})
        for i,(text,d) in enumerate(paths):
            shift=Reader(bytes(32),mode).fragment(words(text))^symbols(16,0x6875)[i%65]
            reader=Reader(shift.to_bytes(4,"little")+bytes(28),mode)
            expected=min((n for y,n in paths if n<=budget and reader.detect(y)==(16,0x6875)),default=None)
            out=select(reader,rows,prepare(rows,reader,budget),budget,16,0x6875)
            assert (out["cost"] if out else None)==expected
