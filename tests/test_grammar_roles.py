"""S30-R. Identical observations can be attached to a different participant."""
from collections import Counter
from itertools import product

import pytest

from research.grammar_example import role_pairs as pairs, role_check as rc
from wassermark import grammar_verb as gv


@pytest.mark.parametrize("language",("en","ru"))
def test_counterfactual(language):
    for verb,style in product(range(gv.V),range(3)):
        row=tuple((verb*(i+3)+style+i)%gv.ge.Q for i in range(6))+(verb,)
        texts=pairs.pairs(row,language,style)
        assert Counter(pairs.words(texts["swap"]))==Counter(pairs.words(texts["witness"]))
        assert pairs.signature(texts["relative"])==pairs.signature(texts["reattach"])
        assert rc.order(texts["relative"]) and rc.order(texts["reattach"])
        assert not rc.order(texts["swap"])
        for name in pairs.NEGATIVE:
            assert gv.extract(texts[name])==gv.extract(texts["source"])
            assert not rc.controlled(texts[name],language)
        for name in pairs.POSITIVE:
            assert rc.controlled(texts[name],language)


def test_limited_grammar():
    # The explicit grammar cannot verify attribution, quotation or real-world truth.
    assert not rc.controlled("", "en")
    assert not rc.order("")
    with pytest.raises(ValueError):
        pairs.pairs((0,)*7,"other",1)
