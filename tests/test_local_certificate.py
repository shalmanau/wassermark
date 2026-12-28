from itertools import product
import os

import numpy as np
import pytest
from scipy.special import gammaincc

from wassermark.local_certificate import LocalCertificate, SCALE, optimize, poisson_upper
from wassermark.local_race import LocalRace
from wassermark.wordcode import words


def test_minplus():
    rng = np.random.default_rng(10)
    d = rng.integers(-500, 300, size=(4, 6))
    d[:, 0] = 0
    table = np.zeros((1, 6), dtype=np.int64)
    for row in d:
        table = optimize(table, row[None])
    for k in range(6):
        expected = min(sum(d[j, x[j]] for j in range(4)) for x in product(range(k+1), repeat=4)
                       if sum(x) <= k)
        assert table[0, k] == expected


def test_tail():
    for m in (1, 2, 8, 64, 256, 511):
        for x in (.125, 1., 9., 100., 500.):
            p = poisson_upper(m, int(x*SCALE))
            assert 0 <= p <= 1
            assert p+1e-14 >= float(gammaincc(m, x))
            assert abs(p-float(gammaincc(m, x))) < 5e-8


def compare(tok, text):
    reader = LocalRace(tok, bytes(32))
    certificate = LocalCertificate(reader)
    tokens = words(text)
    b = certificate.bounds(text)
    summary = b.summary()
    probes = ("a", "я", "water", "вода", "йошкар", "nearby", "ё", "повтор", "сверхъяркий")
    total = 0
    for i in range(len(tokens)+1):
        for action in ("ins", "sub", "delete"):
            if i == len(tokens) and action != "ins":
                continue
            for w in probes if action != "delete" else ("",):
                word = words(w)
                new = " ".join(tokens[:i]+word+tokens[i+int(action != "ins"):])
                d = reader.detect(new)
                if action == "delete":
                    if len(tokens)-1 >= 8:
                        assert gammaincc(d["units"], d["s1"]) <= summary["delete"]+1e-13
                    assert b.delete_n[i] == d["units"]
                    assert 0 <= d["s1"]-b.deleted[i]/SCALE <= d["units"]/SCALE + 1e-12
                else:
                    k = len(tok.encode((" " if i else "")+word[0], add_special_tokens=False).ids)
                    if k > 6:
                        continue
                    values = b.substituted if action == "sub" else b.inserted
                    assert np.all(values[:, i, k-1]/SCALE <= d["s1"]+1e-12)
                    assert gammaincc(d["units"], d["s1"]) <= summary["syntax"][action][k-1]+1e-13
                total += 1
    return total


@pytest.mark.skipif("WM_QWEN_TOKENIZER" not in os.environ, reason="external tokenizer not configured")
def test_actual_reader():
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(os.environ["WM_QWEN_TOKENIZER"])
    assert compare(tok, "Мы ёлку repeat повторяем repeat, да нет да. Ёж-water xRu!") > 100
    assert compare(tok, "a b a b a b a b") > 100
    # Incomplete UTF-8 token fragments must still use the right script.
    assert any("\ufffd" in tok.decode([i]) for i in tok.encode(" й", add_special_tokens=False).ids)
    assert compare(tok, "Буква й часто встречается в словах русский и городской") > 100
