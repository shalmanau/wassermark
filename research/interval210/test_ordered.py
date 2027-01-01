from random import Random
from .ordered import Ordered


def test_count_and_support():
    rng = Random(210)
    for n in range(1, 10):
        for size in range(11):
            a = rng.randrange(1 << n)
            cols = [rng.randrange(1 << n) for _ in range(size)]
            z = Ordered(n, a, cols)
            values = {a}
            for c in cols:
                values |= {v ^ c for v in values}
            expected = sorted(values)
            assert z.size == len(values)
            for i, v in enumerate(expected):
                point, mask = z.select(i)
                got = a
                for j, c in enumerate(cols):
                    if mask >> j & 1:
                        got ^= c
                assert v == point == got
            for x in range((1 << n) + 1):
                assert z.before(x) == sum(v < x for v in values)
            for _ in range(10):
                lo, hi = sorted(rng.choices(range((1 << n) + 1), k=2))
                assert [z.select(j)[0] for j in z.window(lo, hi)] == [
                    v for v in expected if lo <= v < hi
                ]


def test_tag_is_read_in_wire_order():
    from .probe import interval, WIDTH, read
    from wassermark.meaning_compact import _reverse
    from wassermark.meaning_message import pack

    for m in ["спасибо", "Договорились!", "встретимся завтра", "Я тебя люблю!"]:
        narrow, wide = interval(m)
        assert _reverse(narrow[0], WIDTH) == (pack(m)[0] << 9)
        for start, end in (narrow, wide):
            for point in (start, (start + end) // 2, end - 1):
                assert _reverse(point, WIDTH) % 2048 == 512
                assert read(point) == m
