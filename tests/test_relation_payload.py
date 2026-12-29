"""S19. Codebooks, graph observations and support counts."""
from collections import Counter
import itertools
from math import factorial

import numpy as np
import pytest

from research.relation_payload.tasks import cases
from wassermark.relation_payload import (
    RelationGame, WIDTH, _Matching, _volumes, count, edges, extract, pack, rank,
    strict_choices, unpack, unrank,
)


@pytest.mark.parametrize("n",range(2,8))
def test_exact_order_on_even_permutations(n):
    j = 0
    for p in itertools.permutations(range(n)):
        odd = sum(a>b for a,b in itertools.combinations(p,2))%2
        if odd:
            assert rank(p) is None
        else:
            assert rank(p)==j and unrank(n,j)==p
            j += 1
    assert j==factorial(n)//2


def test_small_exhaustive_key_risk():
    n = 3
    perms = list(itertools.permutations(range(n)))
    book = [(perms[0],perms[0]),(perms[3],perms[4])]
    assert all(rank(seq) is not None for pair in book for seq in pair)
    for mask in range(1<<(n*n)):
        a = frozenset(divmod(i,n) for i in range(n*n) if mask>>i & 1)
        b = frozenset({(1,2)})
        candidates = [set(strict_choices(n,e)) for e in [a,b]]
        accept = 0
        for key in itertools.product(perms,repeat=2):
            hits = 0
            for pair in book:
                hits += all(tuple(s[i] for i in p) in c
                            for s,p,c in zip(key,pair,candidates,strict=True))
            assert hits<=1
            accept += hits
        assert accept==len(book)*len(candidates[0])*len(candidates[1])


@pytest.mark.parametrize("n", (3,4,5,6))
def test_permanent_and_bounded_traversal(n):
    rng = np.random.default_rng(94271+n)
    perms = list(itertools.permutations(range(n)))
    for _ in range(8):
        cols = []
        prices = []
        for j in range(2):
            e = frozenset((i,k) for i,k in itertools.product(range(n),repeat=2)
                          if rng.random()<.28)
            col = _Matching(n,e)
            cols.append(col)
            brute = {p:len(frozenset(enumerate(p))^e) for p in perms}
            assert {p for p,v in brute.items() if v<=2}==set(strict_choices(n,e))
            rows = {p:max(0,k-2) for p,k in brute.items()}
            prices.append(rows)
            assert Counter(rows.values())==col.prices
            for budget in (0,1,2,4,10):
                assert set(col.visit(budget))=={(k,p) for p,k in rows.items() if k<=budget}
        expected = Counter()
        for a,b in itertools.product(*(Counter(x.values()).items() for x in prices)):
            expected[a[0]+b[0]] += a[1]*b[1]
        curve = _volumes(cols)
        assert set(curve)==set(expected)
        assert all(v==sum(b for a,b in expected.items() if a<=k) for k,v in curve.items())


@pytest.mark.parametrize("n", (8,10))
def test_all_widths_and_presence(n):
    rng = np.random.default_rng(41319)
    game = RelationGame(rng.bytes(30))
    width = WIDTH[n]
    msgs = [None,b"\0",b"\0B\0",b"\0\0AA","Quiz".encode()]
    for size in range(1,width+1):
        msgs.extend([bytes(size),bytes([255])*size,rng.bytes(size)])
    for data in msgs:
        assert unpack(pack(data,n),n)==data
        text = game.encode(data,animals=n)
        got = game.decode(text)
        assert got.detected and got.data==data and got.cost==0
        assert got.bits==8*len(data or b"")
        assert got.p==pytest.approx(count(n)/factorial(n)**(3 if n==8 else 4))
        assert got.value==(int.from_bytes(data,"big") if data else None)
        assert game.decode(text,soft=True)==got
    for value in (b"", "", bytes(width+1), "паркА", 0):
        with pytest.raises(ValueError):
            game.encode(value,animals=n)
    assert not game.decode("No pairs here.").detected


def test_game_bank_and_all_column_corruptions():
    for case in cases():
        game = RelationGame(case["seed"])
        n = case["animals"]
        word = game.assignment(case["data"],animals=n)
        graph = case["graph"]
        assert graph==edges(word)
        for k in (1,2):
            for missing in itertools.combinations(range(n),k):
                e = tuple(frozenset((i,v) for i,v in col if i not in missing) for col in graph)
                read = game.decode_edges(e,animals=n)
                assert read.detected and read.data==case["data"]
                assert read.volume==(1 if k==1 else 2**len(word))
        for j,col in enumerate(word):
            for i,k in enumerate(col):
                for rival in set(range(n))-{k}:
                    e = list(graph)
                    e[j] = e[j] ^ {(i,k),(i,rival)}
                    read = game.decode_edges(e,animals=n)
                    assert read.detected and read.data==case["data"]
        noisy = tuple(col ^ {(j,word[j][j]),(j,(word[j][j]+1)%n)}
                      for j,col in enumerate(graph))
        read = game.decode_edges(noisy,animals=n)
        assert read.detected and read.data==case["data"]


def test_long_exchange_outside_guarantee_and_soft_cost():
    game = RelationGame(619211)
    word = list(game.assignment("парк"))
    first = word[0]
    word[0] = (first[1],first[0],*first[2:])
    e = edges(word)
    assert not game.decode_edges(e,animals=10).detected
    hit = game.decode_edges(e,animals=10,soft=True)
    assert hit.detected and hit.utf8=="парк"
    assert hit.volume==1+4*45 and hit.cost==2 and hit.p<.001


def test_paragraph_order_and_duplicate_mentions():
    for case in cases():
        text = case["text"]
        seq = [s for part in text.splitlines() for s in part.split(". ") if s]
        changed = ". ".join(reversed(seq))+". "+text
        assert extract(text)==extract(changed)
        assert RelationGame(case["seed"]).decode(changed).data==case["data"]


def test_profile_ambiguity_and_mixed_language_word_forms():
    n,graph = extract("Из Лондона Анна пришла с лисой. Der Bär spielt Geige. The owl plays the guitar.")
    assert n==8 and graph[0]=={(0,0)} and graph[1]=={(0,0)}
    assert graph[2]=={(1,1),(4,0)}
    assert extract("A red fox. A brown owl. A green wolf.")[0]==0

def test_one_missing_clue():
    for case in cases():
        game = RelationGame(case["seed"])
        text = case["text"]
        seq = [s for part in text.splitlines() for s in part.split(". ") if s]
        for i in range(len(seq)):
            hit = game.decode(". ".join(seq[:i]+seq[i+1:]))
            assert hit.detected and hit.data==case["data"]


def test_structural_cost_is_key_free_and_rounded_up():
    from fractions import Fraction
    from math import nextafter
    import re
    from wassermark.relation_payload import structural_cost
    assert structural_cost("A red fox. A brown owl. A green wolf.")==0.
    assert structural_cost("No matching exercise.")==0.
    for case in cases():
        n = case["animals"]
        graph = case["graph"]
        game = RelationGame(case["seed"])
        # Remove every sentence that mentions either of the first two animals.
        parts = re.split(r"(?<=[.!?])\s+",case["text"])
        missing = " ".join(s for s in parts if not re.search(r"\b(?:fox|bear)\b",s,re.I))
        for text,volume in [(case["text"],1),(missing,2**len(graph))]:
            exact = Fraction(count(n)*volume,factorial(n)**len(graph))
            charged = structural_cost(text)
            hit = game.decode(text)
            assert hit.detected and hit.data==case["data"]
            assert hit.p<=charged<.001 and charged>=exact
            assert nextafter(charged,0.)==float(exact)
