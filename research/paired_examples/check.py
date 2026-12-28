"""Mechanism checks before scoring examples. All integer assertions are exact."""
from collections import Counter, defaultdict
from itertools import product, combinations
import json
from math import comb, isqrt
from pathlib import Path
from time import perf_counter

from .code import (DOMAINS, Domain, N, L, P, key, payload, slot, rank, unrank,
                   stage, recover, candidates, group, select)


def field_check():
    valid = (N == 32768 and P == comb(N, 2)-11 and L == 65793
             and all(P%i for i in range(2, 1+isqrt(P))))
    assert valid
    fixed = key(631611)
    for d, domain in enumerate(DOMAINS):
        assert len(domain.x)*len(domain.y) == N
        seen = set()
        for idx in range(N):
            values = domain.values(idx)
            assert stage(domain, *values[:2]) == idx
            for k in range(3):
                v = list(values)
                v[k] = None
                assert recover(domain, *v) == idx
        for c in range(L):
            assert c == slot(*payload(c))
            i, j = select(d, fixed, *payload(c))
            r = rank(i, j)
            assert r < P and fixed[d].read(r) == c and r not in seen
            seen.add(r)
        assert unrank(0) == (0, 1) and rank(*unrank(P-1)) == P-1
    return dict(slots_each=L, triples_each=N, unique_ranks_each=L, families=len(DOMAINS),
                inversions=3*N*len(DOMAINS), prime=P, excluded=comb(N,2)-P)


def mini():
    bank = Domain("mini", range(1,5), range(1,6), ("x","y","z"), ("x","y","z"))
    alphabet = sorted({v for k in range(20) for v in bank.quantities(k)})
    by_rank = {}
    support = defaultdict(set)
    for i, j in combinations(range(20), 2):
        r = rank(i,j)
        objects = bank.quantities(i)+bank.quantities(j)
        by_rank[r] = objects
        for k in range(6):
            support[tuple(sorted(objects[:k]+objects[k+1:]))].add(r)
    assert all(len(s)==1 for s in support.values())
    data = Counter()
    seen = set()
    for r, values in by_rank.items():
        def check(obs, strict):
            observation = tuple(sorted(obs))
            hits = candidates(bank, group(bank, obs))
            assert hits is not None
            assert hits[r] == max(hits.values())
            assert not strict or sum(s == hits[r] for s in hits.values()) == 1
            if observation not in seen:
                # A separate inverted index over all 5-subsets, independent of fives().
                extras = set().union(*(support.get(z, set()) for z in combinations(observation, 5)))
                counts = Counter(observation)
                ref = {x:sum((Counter(by_rank[x]) & counts).values()) for x in extras}
                assert hits == ref, (hits, ref)
                seen.add(observation)
            return len(hits)
        check(values, True)
        data["pairs"] += 1
        for w in alphabet:
            check(values+(w,), True)
            data["insertions"] += 1
        for k, old in enumerate(values):
            rest = values[:k]+values[k+1:]
            check(rest, True)
            data["deletions"] += 1
            for w in alphabet:
                if w == old:
                    continue
                count = check(rest+(w,), False)
                data["substitutions"] += 1
                data["max_candidates_after_substitution"] = max(data["max_candidates_after_substitution"],count)
                data["substitution_unique_before_key"] += count == 1
                assert count <= 6
    return dict(data, distinct_observations=len(seen), alphabet=len(alphabet),
                unique_five_element_multisets=len(support))


def tail_check(p=7, size=2):
    assignments = [tuple(x for x in range(p) if (a*x+b)%p < size)
                   for a in range(1,p) for b in range(p)]
    top = 0
    cases = 0
    for scores in product((0,5,6), repeat=p):
        levels = {t:min(p, size*sum(u >= t for u in scores)) if t else p for t in (0,5,6)}
        observed = [levels[max(scores[i] for i in ix)] for ix in assignments]
        for numerator in set(observed):
            if numerator < p:
                hit = sum(m <= numerator for m in observed)
                assert hit*p <= numerator*len(assignments)
                top = max(top, hit*p/(numerator*len(assignments)))
        cases += 1
    return dict(small_field=p, table_size=size, score_tables=cases, keys=len(assignments),
                checks=cases*len(assignments), max_size_over_bound=top)


if __name__ == "__main__":
    start = perf_counter()
    result = {"fields":field_check(), "permutation_tail":tail_check(), "small":mini()}
    result["seconds"] = perf_counter()-start
    print(json.dumps(result, indent=2))
    Path(__file__).with_name("check.json").write_text(json.dumps(result,indent=2)+"\n")
