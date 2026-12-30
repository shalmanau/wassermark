from itertools import combinations
import random
import pytest
from wassermark.meaning_select import Choice
from research.meaning_select.wide import search


@pytest.mark.parametrize('seed',range(8))
def test_wide_selection_matches_exhaustive_with_shared_boundaries(seed):
    rng=random.Random(seed)
    for trial in range(12):
        choices=[]
        for _ in range(11):
            a=rng.randrange(9)
            choices.append(Choice(a,a+rng.randrange(1,5),rng.randrange(64),rng.randrange(8)*.25))
        possible={}
        for count in range(len(choices)+1):
            for subset in combinations(choices,count):
                ordered=sorted(subset,key=lambda c:c.start)
                if any(a.end>b.start for a,b in zip(ordered,ordered[1:])):continue
                value=0
                for c in ordered:value^=c.delta&15
                cost=sum(c.cost for c in ordered)
                possible[value]=min(possible.get(value,float('inf')),cost)
        for target in range(16):
            indices,exact=search(choices,target,4)
            assert exact
            if target not in possible:assert indices is None
            else:assert sum(choices[i].cost for i in indices)==possible[target]


def test_bounded_projection_returns_verified_indices_only():
    rows=[Choice(j,j+1,1<<j,j) for j in range(64)]
    assert search(rows,5,64,limit=32)==((0,2),False)
    assert search(rows,(1<<63)+3,64,limit=32)==(None,False)
    assert search([rows[-1]],1<<63,64)==((0,),True)
