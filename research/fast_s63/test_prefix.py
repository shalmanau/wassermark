import pytest

from research.fast_s63.prefix import PrefixGuard


class Tokens:
    def id_to_token(self,i):
        return {1:"ĠCat",2:"Ġcat",3:"Ġcats",4:"cat",5:"!"}.get(i)


def test_tail_price_counts_current_position_and_equivalent_tokens():
    guard=PrefixGuard(Tokens())
    assert guard.stop(1,[1,2,3],[.009,.008,.983],1)
    assert not guard.stop(1,[1,2,3],[.009,.008,.983],2)
    assert not guard.stop(1,[1,3],[.01,.99],1)
    assert not guard.stop(1,[4],[1.],1)
    assert not guard.stop(5,[5],[1.],1)
    assert not guard.stop(None,[1],[1.],1)


def test_bad_calls_rejected():
    with pytest.raises(ValueError):
        PrefixGuard(Tokens(),float("nan"))
    with pytest.raises(ValueError):
        PrefixGuard(Tokens()).stop(1,[1],[1.],0)
    with pytest.raises(ValueError):
        PrefixGuard(Tokens()).stop(1,[1],[1.],8)
