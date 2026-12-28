from itertools import product

import numpy as np
import pytest

from wassermark.phrase_code import PhraseCode
from wassermark.wordcode import Option, lexical_text, words


def groups():
    return [[Option('One blue camera.',0), Option('A small blue camera.',1)],
            [Option('Two large boxes!',0), Option('Two blue containers.',1), Option('Both cases.',3)],
            [Option('Lamps are on.',0),Option('Lights turned on.',1.2)]]


@pytest.mark.parametrize('pairs', [False, True])
@pytest.mark.parametrize('modulus', [3,11,101,401,2003])
def test_costs_against_enumeration(pairs, modulus):
    code = PhraseCode(b'test', 1, modulus=modulus, pairs=pairs)
    opts = groups()
    truth = np.full(modulus,np.inf)
    for combination in product(*opts):
        phrase = ' '.join(o.text for o in combination)
        r = code._sum(words(phrase))
        truth[r] = min(truth[r], sum(o.cost for o in combination))
    table = code.table(opts)
    np.testing.assert_allclose(table.costs,truth)
    assert np.isfinite(truth).sum() == table.count
    for target in range(modulus):
        answer = table.recover(target)
        if not np.isfinite(truth[target]):
            assert answer is None
            continue
        assert code._sum(words(answer.text)) == target
        assert answer.price == pytest.approx(truth[target])
        assert sum(g[i].cost for g,i in zip(opts,answer.indices,strict=True)) == pytest.approx(answer.price)
        for bit in (0,1):
            alternate = PhraseCode(b'test',(bit-target)%modulus,modulus=modulus,pairs=pairs)
            out = alternate.send(table,bit)
            assert alternate.read(lexical_text(out.text).upper()) == bit


def test_null_by_all_offsets():
    text = 'Первые люди на Луне были астронавтами из Соединённых Штатов.'
    result = [PhraseCode(b'fixed',i).read(text) for i in range(401)]
    assert result.count(0) == result.count(1) == 1
    assert result.count(None) == 399


def test_permuted_words_change_pair_statistic_only():
    x,y = 'blue red green'.split(), 'red blue green'.split()
    a,b = (PhraseCode(b'toy',0,pairs=p) for p in (False,True))
    assert a._sum(x) == a._sum(y)
    assert b._sum(x) != b._sum(y)


def test_refuse_empty_and_short():
    c = PhraseCode(b'toy',0)
    for g in ([],[[]],[[Option('!',0)]],[[Option('illegal',-1)]]):
        with pytest.raises(ValueError):
            c.table(g)
    assert c.read('Just one short sentence.') is None
    with pytest.raises(ValueError):
        c.send(c.table(groups()), True)
