from collections import Counter
from itertools import product

import numpy as np

from wassermark.wordcode import words
from .control import shift_moments
from .reader import INF, Book, Option, demo_shift, minimum
from .stream import PROFILES, PRIMARY, SHORT, Stream, read
from .search import Exact, coverage, dimensions, restore, sparse, targets, write


def groups():
    variants = [
        ["На рассвете они пришли.", "Они на рассвете пришли."],
        [" Потом мы вернулись в порт.", " Мы потом вернулись в порт.", " В порт мы потом вернулись."],
        ["\n\nНачалась гроза.", "\n\nГроза началась."],
        [" А вечером я уснул.", " А я вечером уснул."],
    ]
    return [[Option(tuple(words(t)),t,2*j) for j,t in enumerate(row)] for row in variants]


def test_profile_law():
    for pr in PROFILES:
        distinct = list(pr.values())
        assert len(distinct)==len(set(distinct))
        hits = Counter(pr.decode(137,z) for z in range(pr.p))
        assert hits[None]*100==99*pr.p
        for v in distinct:
            loc = pr.interval(v)
            assert hits[v]==len(loc) and pr.decode(0,loc.start)==v
    assert PRIMARY.width==736 and SHORT.width==1212
    assert PRIMARY.interval('е')!=PRIMARY.interval('ё')


def test_direct_read_and_single_token_updates():
    stream = Stream(75)
    for n in range(1,8):
        for seq in product(("глядя","вдаль"),repeat=n):
            d = "далеко"
            start = stream.score(seq)
            for i in range(len(seq)+1):
                assert start+stream.insertion(seq,i,d)==stream.score(seq[:i]+(d,)+seq[i:])
                if i<len(seq):
                    assert start+stream.substitution(seq,i,d)==stream.score(seq[:i]+(d,)+seq[i+1:])
                    assert start+stream.removal(seq,i)==stream.score(seq[:i]+seq[i+1:])
    for msg in ("ё","h","hu","mark"):
        texts = ["Ёж ждёт. \nЁж ушёл?", "еж ждет еж ушел", "ЕЖ 12! ЖДЕТ, еж... ушел"]
        z = (PRIMARY.interval(msg).start-stream.score(words(texts[0])))%PRIMARY.p
        assert all(read(t,75,PRIMARY,z)==msg for t in texts)
        assert read("123!...",75,PRIMARY,z) is None


def test_sweep():
    for p in (7,11,13):
        ranks = [0,0,1,2,6,p-2,p-1]
        for width in range(1,p):
            direct = [sum((r+z)%p<width for r in ranks) for z in range(p)]
            for z in range(p):
                assert shift_moments(ranks,p,width,z)==(direct[z],sum(x*x for x in direct))


def test_dense_sparsity_and_ties():
    rows = groups()
    for seed in range(4):
        book = Book('pairs',seed,11)
        table = Stream(seed)
        ref = []
        for path in product(*(range(len(r)) for r in rows)):
            total = table.score(words(restore(rows,path)))%11
            ref.append((sum(row[j].edits for row,j in zip(rows,path)),path,total))
        dp = Exact(book,rows)
        assert np.array_equal(dp.costs,minimum(book,rows))
        for budget,width in product((0,2,8,15),(1,3,7)):
            curve = 0
            for z in range(11):
                wanted = tuple((t-z)%11 for t in range(width))
                expected = min(((d,path) for d,path,x in ref if d<=budget and x in wanted),default=None)
                curve += int(expected is not None)
                assert dp.choose(budget,wanted)==expected
                for cut in range(5):
                    assert sparse(book,rows,budget,cut,wanted)==expected
            assert coverage(dp.costs,budget,width)==curve


def test_end_to_end_short_profile():
    for rows in (groups(),groups()[:1]):
        shift = (SHORT.interval('h').start-Stream(101).score(words(restore(rows,[1]*len(rows)))))%SHORT.p
        price,path = write(rows,101,SHORT,shift,'h',30)
        text = restore(rows,path)
        assert read(text,101,SHORT,shift)=='h'
        assert text.count('\n\n')==int(len(rows)>1)
