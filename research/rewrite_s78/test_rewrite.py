"""Small deterministic tests. No corpus, weights or API access."""
from math import log, log2

import numpy as np
import pytest

from research.rewrite_s78.audit import (
    analyze, capacity, check_nli, pair_count, positions, sample, verify_patch, verify_rows,
)
from research.rewrite_s78.batch import (
    Patch, candidate_positions, fragments, gain, normalized, payload, rank, top_ids,
)
from research.rewrite_s78.source import source_subset


def test_byte_ranges_and_exact_reconstruction():
    text="Я нашла книгу."
    word=" нашла".encode()
    pieces=["Я".encode(),word[:2],word[2:4],word[4:]," книгу".encode(),b"."]
    class Dummy:
        @staticmethod
        def tags(x):
            return {1}
    rows=list(candidate_positions(text,[(3,4,0,text)],pieces,Dummy()))
    assert len(rows)==7
    assert (rows[0][0],rows[0][1],rows[0][2])==(3,6,"нашла")
    assert rows[-1][-2:]==(4,5)
    assert verify_patch(text, "Я купила книгу.",[2])==[(2,"нашла","купила")]
    for invalid in ("Ты купила книгу.", "Я Купила книгу.", "Я купила книги.",
                    "Я купила книгу!", "Я ненавижу книгу."):
        with pytest.raises(ValueError):
            verify_patch(text,invalid,[2])


def test_chunk_coordinates_without_crossing_a_word():
    s=["Пятый дом стоит среди деревьев.","Здесь тихо.","И там."]
    periods=list(fragments(s,lambda t:t.split(),4))
    assert len(periods)==3
    for text,locations in periods:
        for i,j,z,t in locations:
            assert text[z:z+len(t)]==s[i][j:j+len(t)]==t
        assert len(text.split())<=4
    assert source_subset("Пусто.") is None
    assert len(source_subset("Да "*74+"нет. Не завершено"))==1


def test_ranking_ties_duplicates_and_numerics():
    xs=np.array([-2.,1.,3.,1.,1.,-1.],dtype=np.float32)
    assert set(top_ids(xs,k=3))=={1,2,3}
    assert np.isclose(np.exp(normalized(xs,np.arange(len(xs)))).sum(),1)
    assert gain(-4,-10)==-4+log(20)
    a=Patch(0,0,3,"дом",0,1,1,-1,-1)
    b=Patch(0,0,3,"лес",0,1,2,-2,-6)
    assert rank([a,b,a],"P")==[a,b]
    assert rank([a,b,a],"G")==[b,a]


def test_pairs_and_nested_choices():
    doc=dict(doc="fixture",sentences=["Дети нашли старую книгу."])
    patches=[Patch(0,5,10,"взяли",1,2,1,-1,-1),Patch(0,5,10,"купили",1,2,2,-2,-6),
             Patch(0,11,17,"новую",3,4,3,-3,-5)]
    rows=payload(doc,patches)
    assert len(rows)==5
    verify_rows(rows,[doc])
    by=positions(rows)
    assert len(by)==2
    passing=[len(r["locations"])==1 for r in rows]
    assert pair_count(rows,by,passing,"P")==dict(n=1,both_single=1,combined=0,both_and_combined=0)
    stats=analyze(rows,[doc],passing)["GN"]["docs"]["fixture"]
    assert stats["bits_any"]==stats["bits_two"]==log2(6)
    assert stats["bits_one"]==2
    assert capacity({})["bits_any"]==0
    selected=sample(rows,[doc],[False]*len(rows))
    assert len(selected)==2
    assert all(r["pair_ids"]["GN"] is None for r in selected)


def test_both_directions_required_in_qc():
    a=dict(src="вход",alt="выход")
    x=dict(entailment=.95,neutral=.02,contradiction=.03)
    y=dict(entailment=.8,neutral=.18,contradiction=.02)
    b=dict(a,nli=dict(entailment=.8,contradiction=.03,forward=x,backward=y))
    assert check_nli([a],[b])==[False]
    b["nli"].update(backward=x,entailment=.95)
    assert check_nli([a],[b])==[True]
    b["nli"]["contradiction"]=.01
    with pytest.raises(ValueError):
        check_nli([a],[b])
