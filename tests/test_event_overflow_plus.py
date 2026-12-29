"""S37+ shape exceptions and exact combinatorial prices."""
from fractions import Fraction
from itertools import product
import pytest

from research.event_overflow import check_plus, plus
from wassermark import event_code as ec


def test_exact_classification():
    report = check_plus.summary()
    assert sum(x["profiles"] for x in report["profiles"].values()) == 39
    assert sum(x["safe"] for x in report["profiles"].values()) == 35
    assert report["shortened"]["real_sum"] == 3260126561989927688646
    assert report["orientation"] == {"n2_profiles":3375, "n3_profiles":260}


@pytest.mark.parametrize("n", range(2, 9))
def test_repeated_same_size_and_optional_rows(n):
    code = ec.EventCode(ec.EventKey.demo(864907, q=plus.Q), version="insert")
    l = plus.length(n)
    f = n+l
    initial = code.encode(bytes(n))
    # Every additional row repeats one old row. The original slot is unique.
    full = initial + initial[:l]
    assert set(code._exact(full, n)) == {ec.number(bytes(n))}
    single, conflict = plus.probabilities(n, full)
    assert single > 0 and conflict == 0
    assert plus.planned(f, 3*f, f)[0] == n
    assert plus.planned(10**4, 10**4+2*f, f)[0] == n
    assert plus.planned(10**4, 2*10**4+f, f)[0] == n
    assert max(plus.conditional(n).values()) <= Fraction(39, 1158721600)


@pytest.mark.parametrize("n", range(2, 9))
def test_disjoint_columns_are_most_expensive(n):
    f = n+plus.length(n)
    rows = tuple((i,)*3 for i in range(f))
    exact, both = plus.probabilities(n, rows)
    partial = rows[:-1] + ((0, f-1, f-1),)
    assert both > 0 and 0 < plus.probabilities(n, partial)[0] < exact
    with pytest.raises(ValueError):
        plus.probabilities(n, rows[:-1])


def test_pair_digit_dp_shortened():
    for m in (1, 7, 9, 23, 24, 25):
        for delta in product(range(7), repeat=2):
            brute = sum(((j % 5-i % 5) % 7, (j//5-i//5) % 7) == delta
                        for i,j in product(range(m), repeat=2))
            assert brute == plus.digit_pairs(m, 5, 7, delta)


def test_conditional_attainment_and_64bit_witness():
    from research.event_overflow.attain import report
    result = report()
    assert [s["compatible"] for s in result["sharp"]] == [39, 46, 12, 12, 120, 630]
    assert result["other"]["lower_witness"] == 247
    assert result["other"]["mask_bound"] == 426
