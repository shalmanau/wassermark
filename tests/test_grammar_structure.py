"""S30d. The realization, including cases, must leave the detector unchanged."""
from itertools import product

import pytest

from research.grammar_example import structure as st
from wassermark import grammar_verb as gv


@pytest.mark.parametrize("language",("en","ru"))
def test_realization(language):
    q=gv.ge.Q
    for i,verb,style in product(range(q),range(gv.V),range(3)):
        row=tuple((i*(j+1)+7*j)%q for j in range(6))+(verb,)
        text=st.render(row,language,style)
        assert tuple(frozenset({v}) for v in row)==gv.extract(text)
        assert text[0].isupper() and text.count(".")==1
        if language=="ru" and gv.ACTIONS[verb][0]=="brought":
            assert " к " in text or " ко " in text
        if language=="en" and gv.ACTIONS[verb][0]=="carried":
            assert " past the " in text


def test_filter_and_selection():
    dominant=(0,0,0,0,0,0,0)
    incompatible=(0,0,0,18,0,0,0)
    assert st.merit(incompatible) is None
    assert st.best([incompatible]*3) is None
    assert st.best([incompatible,dominant,incompatible])==dominant
    assert st.kind(dominant,0)==0 and st.kind(dominant,1)==1 and st.kind(dominant,2)==2
