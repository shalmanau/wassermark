"""S28. Public assignment counts, contradiction diagnostics and routing."""
from itertools import chain
from math import perm

import pytest

from research.event_links.verify import run
from wassermark.event_code import EventKey
from wassermark.event_extra import Q, render, terms
from wassermark.event_links import LinkReader, public_plan


def test_price_and_coloring_certificate():
    result = run()
    assert sum(r["graphs"] for r in result["graphs"]) == 4736
    assert max(r["joint_bound"] for r in result["prices"]) < .000993


def test_conflicting_components_and_tight_duplicate_debit():
    # Two distinct owners share one city. The assignments are incompatible.
    first, second = terms(((0,0,0),(1,0,None)))
    text = " ".join(first)+". "+" ".join(second[:2])+"."
    linked = public_plan(text)
    plain = public_plan(text,links=False)
    assert linked.sizes==(2,1,1) and linked.assignments==0
    assert linked.base_price==plain.base_price<.000218
    assert plain.assignments==8 and plain.total<.001
    assert not LinkReader(EventKey.demo(173,q=Q)).detect(text,standalone=True).detected


@pytest.mark.parametrize("n",range(2,9))
def test_public_cost_and_separation_of_claims(n):
    k = EventKey.demo(700+n,q=Q)
    reader = LinkReader(k)
    uncoupled = LinkReader(k,links=False)
    for data in (None,bytes(n),b"\xff"*n):
        rows = reader.book.encode(data,n=n)
        text = render(rows)
        hit = reader.detect(text)
        assert hit.p<.001 and hit.detected and hit.source=="s26b"
        assert hit.size==n and hit.data==data and hit.binding=="all_rows"
        assert not reader.detect(text,alpha=hit.p/2).detected
        names = list(chain.from_iterable(terms(rows)))
        separated = ". ".join(names[:-2]+names[:-2])
        result = reader.detect(separated)
        assert result.detected and result.data==data and result.size==n
        assert result.source=="links" and result.binding=="unlinked"
        assert public_plan(separated).assignments==perm(n,n)**3
        swapped = [list(row) for row in rows]
        swapped[0][1],swapped[1][1] = swapped[1][1],swapped[0][1]
        bad = render(swapped)
        assert not reader.detect(bad,standalone=True).detected
        loose = uncoupled.detect(bad,standalone=True)
        assert loose.detected and loose.data==data and loose.binding=="conflicting_rows"
        # Ordinary S26b can correct both cells for n >= 3, even if they conflict.
        combined = reader.detect(bad)
        assert combined.detected == (n>=3)
        if combined.detected:
            assert combined.binding=="conflicting_rows" and combined.source=="s26b"


def test_repeated_disjoint_pairs_join_transitively():
    det = LinkReader(EventKey.demo(173,q=Q))
    rows = det.book.encode(None,n=3)
    text = ". ".join(p for a,b,c in terms(rows) for p in (a+" "+b, b+" "+c))
    assert public_plan(text).assignments==6
    hit = det.detect(text,standalone=True)
    assert hit.detected and hit.bits==0 and hit.binding=="partial_links"
