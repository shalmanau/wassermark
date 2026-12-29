from itertools import product

from .reader import Book, INF, METHODS, Option, demo_shift, meet, minimum, read, render
from wassermark.wordcode import words


def grid():
    sets = [
        ["Сперва жил дома.", "Жил сперва дома.", "Поначалу жил дома."],
        ["Ходил в школу.", "В школу ходил."],
        ["Выпускал журнал.", "Журнал выпускал."],
        ["Я вернулся осенью.", "Осенью я вернулся.", "Я осенью вернулся."],
    ]
    return [[Option(tuple(words(s)),s,j) for j,s in enumerate(row)] for row in sets]


def test_shortest_and_read_only_selected_text():
    rows = grid()
    for mode,seed in product(METHODS,range(5)):
        p = 13
        shift = demo_shift(seed,p)
        brute = [None]*p
        for path in product(*(range(len(r)) for r in rows)):
            text = render(rows,path)
            idx = Book(mode,seed,p).run(text)
            item = sum(path),path
            if brute[idx] is None or item<brute[idx]:
                brute[idx] = item
            expected = (idx+shift)%p
            assert read(text.upper().replace(" "," \n  "),mode,seed,shift,p,4)==(
                expected if expected<4 else None)
        book = Book(mode,seed,p)
        costs = minimum(book,rows)
        assert tuple(costs)==tuple(INF if v is None else v[0] for v in brute)
        for cut,budget,target in product((1,2,3),(0,2,10),range(p)):
            result = meet(book,rows,budget,cut,target)
            expected = brute[target]
            assert result==(expected if expected and expected[0]<=budget else None)


def test_all_shifts_and_no_content():
    rows = grid()
    text = render(rows,[1,0,1,1])
    for mode in METHODS:
        labels = [read(text,mode,33,s,31,5) for s in range(31)]
        assert labels.count(None)==26 and sorted(n for n in labels if n is not None)==list(range(5))
        assert read("",mode,33,0,31,5) is None
        assert read("... !",mode,33,0,31,5) is None
