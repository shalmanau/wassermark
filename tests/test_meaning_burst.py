import itertools
from random import Random
import pytest
from wassermark.meaning_burst import windows, read
from wassermark.meaning_spread import Layer
from wassermark.meaning_channel import recover, Found


def brute(y, k, b):
    if k > len(y):
        return
    layer = Layer(len(y) - k + 1, b)
    for i in range(layer.n):
        for x in range(1 << b):
            v = layer.value(y[:i] + (x,) + y[i + k :])
            if not v % (1 << layer.r):
                yield i, x, v >> layer.r


def test_brute_all_short_bursts():
    for m in range(5):
        for y in itertools.product(range(4), repeat=m):
            for k in range(m + 2):
                assert list(windows(y, k, 2)) == list(brute(y, k, 2))


def test_long_and_degenerate_bursts():
    rng = Random(209)
    for b in (3, 5, 7):
        for m in (8, 13, 39):
            for k in (0, 1, 2, 3, 4, m):
                y = tuple(rng.randrange(1 << b) for _ in range(m))
                assert list(windows(y, k, b)) == list(brute(y, k, b))
    with pytest.raises(ValueError):
        list(windows((1,), -1))


def test_no_dictionary_of_abbreviations():
    doc = "снова. позже. внутри. следующий. в 48. снова. зима. поэтому. после. внутри. лет"
    f = Found("f2bd649d", "P")
    assert recover(doc) == f == read(doc)
    for k in (2, 3, 4):
        t = doc.replace("поэтому", "! ".join(["вчера"] * k))
        assert read(t) == Found(f.message, "P", True)


def test_false_start_does_not_consume_resynchronisation():
    from wassermark.meaning_burst import receive, extra

    doc = "снова. позже. внутри. следующий. в 48. снова. зима. поэтому. после. внутри. лет"
    cut = doc.replace("поэтому. ", "")
    assert recover(cut) is None
    assert receive(cut) == Found("f2bd649d", "P", True)
    assert extra(cut, iter((0,))) == extra(cut, (0,)) == receive(cut)
    assert receive("страница 211") is None


def test_output_length_and_generator():
    import re
    from wassermark.meaning_transport import write
    from wassermark.meaning_burst import receive
    from wassermark.meaning_text import Edit, words

    text = "Заявки примут позже срока. " * 19 + "План готов. " * 9
    bank = [Edit(*m.span(), "чуть позднее", 0.1) for m in re.finditer("позже", text)]
    assert len(words(text)) == 94
    packet = write(
        text, "2", iter(bank), modes=("N",), compatibility=False, release=True
    )
    assert packet and len(words(packet.text)) > 94
    assert receive(packet.text) == Found("2", "N")
