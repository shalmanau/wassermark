from fractions import Fraction

from research.semantic_examples.weighted_trial import (
    normalized, numbers, quantity, variants, weights,
)


def test_registered_number_rules():
    s = "  Three 42 and 42, then 3,500, 60,001, 3.14, 14/7, -15 or 0? "
    assert numbers(normalized(s)) == {42,3500}
    assert normalized("  Is 42   TRUE?") == normalized("is 42 true?")
    assert numbers("60,000 60000 34,000.5 0.14 0,14") == {60000}


def test_rounding_half_up_and_zero():
    assert quantity(0,0,0,True)[0] == ("speed",Fraction(145,18))
    assert quantity(0,0,1,True)[0] == ("time",18)
    assert quantity(0,0,2,True)[0] == ("length",200)
    assert quantity(1,0,1,True)[0] == ("time",360)
    assert quantity(2,0,0,True)[0] == ("power",10)
    assert quantity(2,0,2,True)[0] == ("energy",5)
    assert quantity(3,0,2,True)[0] == ("area",1700)
    assert quantity(4,64+5,2,True)[0] == ("usd",170)
    assert quantity(5,0,0,True)[0] == ("mass",200)


def test_controls_and_pairs():
    from collections import Counter
    assert weights([(8,5,40)],Counter({8:10,40:3})) == {
        "uniform":[1], "round5":[4], "aqua":[44]
    }
    for domain in range(6):
        assert len(list(variants(domain,0,True))) == 12
        assert len(list(variants(domain,0,False))) == 3
