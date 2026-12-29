from itertools import product
from random import Random

import pytest

from wassermark.wordcode import words

from .engine import R, RAW, M, PROFILES, mass, rank, read, targets, suffix, unrank, ranks
from .patches import automatic, manual, sentences, versions


def test_cyclic_union():
    rng = Random(2157)
    for r in range(2,32):
        for _ in range(40):
            starts = [rng.randrange(r) for _ in range(rng.randrange(12))]
            intervals = [sorted(rng.sample(range(r+1),2)) for _ in range(rng.randrange(5))]
            truth = sum(any(a <= (v+i)%r < b for a,b in intervals for v in starts)
                        for i in range(r))
            assert mass(starts,intervals,r) == truth


def test_monotonic_unranking():
    original = "Сейчас я веду кружок и читаю лекции. Однажды я увидел первый прототип."
    rows = [versions(s,automatic(s)) for s in sentences(original)]
    assert len(rows)==2 and len(rows[0])>3 and len(rows[1])>=2
    for budget in (0,1,2,4,10):
        paths = sorted([a for a in product(*rows) if sum(v.edits for v in a)<=budget],
                       key=lambda a:sum(v.edits for v in a))
        ways = suffix(rows,budget)
        labels = ranks(rows,ways)
        assert len(paths) == len(labels) == sum(ways[0])
        assert len({tuple(words("".join(v.text for v in p))) for p in paths}) == len(paths)
        for i,p in enumerate(paths):
            assert list(p)==unrank(rows,ways,i)
            assert rank(" ".join(words("".join(v.text for v in p))).encode()) == labels[i]
        with pytest.raises(IndexError):
            unrank(rows,ways,len(paths))


def test_guards():
    assert not automatic("Я не принимал участие в этой встрече.")
    assert not automatic("«Вот что я видел в детстве», — сказал он.")
    s = "В 2024 году мы создали макет."
    for changes in [[["2024 году","2025 году"]],[["макет","Макет"]],[["нет","да"]]]:
        with pytest.raises(ValueError):
            manual(s,changes)
    rows = versions(s,manual(s,[["создали макет","сделали макет","сделали"],
                                ["макет","модель"]]))
    assert len(rows)==3
    assert not any(len(item.changes)>1 for item in rows)


def test_targets():
    text = "Это короткая фраза."
    h = rank(" ".join(words(text)).encode())
    for profile in PROFILES:
        for l,r in targets(profile):
            for x in (l,r-1):
                assert read(text,(x-h)%R,profile)==(16,RAW)
                assert read(text.upper()+" 2023!",(x-h)%R,profile)==(16,RAW)
            for x in (l-1,r):
                assert read(text,(x-h)%R,profile)!=(16,RAW)
        assert read("12345",1,profile) is None
    assert M==676


def test_published_readback():
    from .run import read as load
    from .summary import group
    report = group(load("results.json"),load("grades.json"))
    assert report["editor"]["one"]["grade"]["111"] == 12
    assert report["editor"]["agreed"]["grade"]["111"] == 15
    assert report["auto"]["one"]["hits"] == 0
    assert report["auto"]["agreed"]["hits"] == 2
    assert not any(report[r][m]["passes"] for r in report for m in ("one","agreed"))
