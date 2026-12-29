from collections import Counter, defaultdict
from itertools import combinations

from wassermark.paired_examples import DOMAINS, Domain, key, rank, select
from research.semantic_sum.reader import candidates, lists, observations, read


def rows(encoded, n):
    observations = tuple((k,value) for k,row in enumerate(encoded) for value in row)
    for received in combinations(observations,n):
        yield tuple(tuple(sorted(v for i,v in received if i==k)) for k in range(3))


def test_exhaustive_realizable_fives_and_sixes():
    small = Domain("mini", range(1,5), range(1,6), ("a","b","c"), ("a","b","c"))
    pair_to_fives = defaultdict(set)
    pair_to_sixes = defaultdict(set)
    divisors = Counter(small.values(i)[2] for i in range(20))
    for i,j in combinations(range(20),2):
        r = rank(i,j)
        raw = observations(small, r)
        for case in rows(raw,5):
            pair_to_fives[case].add(r)
        for case in rows(raw,6):
            pair_to_sixes[case].add(r)
    assert len(set.union(*pair_to_fives.values())) == 190
    for case, valid in pair_to_fives.items():
        assert lists(small, *case) == valid
        a,b,c = case
        if len(a)==len(b)==1 and a[0]*b[0] in c[:2]:
            assert len(valid) == divisors[c[2]-a[0]*b[0]]-int(c[0]==c[1])
        else:
            assert len(valid)<=2
    for case, valid in pair_to_sixes.items():
        assert len(valid) == 1
        found = candidates(small, [Counter(z) for z in case])
        assert {k for k,v in found.items() if v>=6} == valid


def test_repeated_values_and_total():
    for d,dom in enumerate(DOMAINS):
        fields = key(655537)
        a,b = select(d,fields,16,61440)
        values = observations(dom,rank(a,b))
        readings = [f"{v} {unit}" for series,unit in zip(values,dom.display) for v in series]
        assert read(" and ".join(readings),fields).value == 61440
        assert read(" and ".join(readings[:4]+readings[-1:]),fields).value == 61440
        assert not read(" and ".join(readings[:4]),fields).detected
        assert read(" and ".join(readings+readings),fields).score == 7


def test_invalid_sum_and_cost_guard():
    dom = DOMAINS[0]
    assert not lists(dom,(5,),(5,),(25,50,74))
    assert candidates(dom, [Counter([5,6]),Counter([5,10]),Counter([25,60,85])],
                      budget=0) is None


def test_divisor_limit_all_tables():
    for dom in DOMAINS:
        counts = Counter(dom.values(i)[2] for i in range(len(dom.x)*len(dom.y)))
        assert max(counts.values()) <= 81
