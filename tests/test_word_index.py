from itertools import permutations
import re

import numpy as np
import pytest

from wassermark.word_index import (ACCEPT, COUNT, MOD, PRICE, WordIndex, choose,
                                   interval, inverse, suffix)
from wassermark.live_mark import MarkError
from wassermark.prose_codec import _index, _payload

TERMS = ("библиотека экскурсия коллекция рукопись экспедиция карта фотография "
         "архив альбом город музей площадь аэропорт станция пароход художник "
         "поезд выставка художница история экспонат старина печать символ").split()


def test_single_family_price_and_catalogue_boundary():
    previous = 0
    for i in range(COUNT):
        lo, hi = interval(i)
        assert lo == previous
        assert inverse(lo) == inverse(hi-1) == i
        previous = hi
    assert previous == ACCEPT
    assert inverse(previous) is None
    assert PRICE <= .001
    for message in (None, b'\0', b'\0\0', b'\0\x02', b'\xff\xff', b'ok', b'zzz', 'яя'.encode()):
        assert _payload(_index(message)) == message and _index(message) < COUNT
    with pytest.raises(MarkError):
        interval(COUNT)


def test_two_half_matching_is_exact():
    rng = np.random.default_rng(576300)
    for k in range(4, 8):
        n = 7
        for trial in range(5):
            if trial == 1:  # every possible sum is zero
                table = np.zeros((k,n), dtype=np.int64)
                lo, hi = 0, 1
            else:
                table = rng.integers(MOD, size=(k,n))
                lo = int(rng.integers(MOD-1))
                hi = min(lo + int(rng.integers(MOD//30))+1, MOD)
            def value(row):
                return sum(int(line[j]) for j,line in zip(row,table,strict=True))%MOD
            oracle = min(((sum(row),row) for row in permutations(range(n), k) if lo<=value(row)<hi),default=(0,None))
            assert choose(table,lo,hi) == oracle[1]


def test_retype_and_detached_index_is_explicit():
    key = bytes(range(32))
    for raw in (None, b'hu', b'\0\0', 'аб'.encode(), b'\xff\xff'):
        selected = WordIndex(key).find(TERMS, raw)
        assert selected and len(selected) == len(set(selected))
        label = "Слова из текста: " + ", ".join(selected) + "."
        body = "Рассказ о путешествии и библиотеке."
        assert suffix(label) is None
        assert suffix(body+" "+label+" "+label) is None
        assert not WordIndex(key).detect(body)['detected']
        for description in (body, body.replace("путешествии", "встрече")):
            text = description+"\n\n"+label
            for typed in (text, re.sub(r"[^\w]+"," ",text).upper().replace("Ё","Е")):
                hit = WordIndex(key).detect(typed)
                assert hit["detected"] and hit["hex"] == (raw.hex() if raw is not None else None)
                assert hit["p"] <= .001


def test_bad_topics_and_inputs():
    w = WordIndex(bytes(range(32)))
    assert not w.find(TERMS[:3], b"hu")
    assert not w.detect("О пути. Слова из текста: тот дом сад сад.")["detected"]
    with pytest.raises(MarkError):
        w.find(["путь", "путь", "город", "окно"], None)
    with pytest.raises(MarkError):
        w.find(TERMS, b'\0\0\0')
    with pytest.raises(MarkError):
        w.write('Абзац. Слова из текста: поезд, музей, площадь, аэропорт.', b'hu')

