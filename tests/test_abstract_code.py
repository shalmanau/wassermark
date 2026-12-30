"""Small exhaustive checks independent of the recurrence and the UI."""
from itertools import combinations
from types import SimpleNamespace
import numpy as np
import pytest

from wassermark.abstract_code import align, book, read, split


@pytest.mark.parametrize('n',range(4,17))
def test_constant_weight_exhaustive(n):
    code = book(n)
    groups = [[] for _ in range(n-1)]
    for pick in combinations(range(1,n),code.k-1):
        groups[sum(pick)%(n-1)].append((0,*pick))
    selected = max(groups,key=len)
    assert len(selected) == code.size
    for i,rows in enumerate(selected):
        assert code.unrank(i)==rows
        assert code.rank(rows)==i
        for erase in range(code.k):
            assert code.repair(rows[:erase]+rows[erase+1:])==rows


@pytest.mark.parametrize('width,n',[(4,11),(8,16),(16,25),(32,42),(64,75)])
def test_extremes(width,n):
    code = book(n)
    assert book(n-1).capacity<width<=code.capacity
    vec = np.eye(n)
    for value in (0,1,(1<<width)-1):
        ids = code.select(vec,value,width)
        assert tuple(sorted(set(ids)))==ids
        for parts in (ids,ids[1:],ids[:-1]):
            r = read(code,vec[list(parts)],width)
            assert r.value==value and r.corrected==(ids!=parts)


def test_alignment():
    rng = np.random.default_rng(411)
    for k in range(1,8):
        scores = rng.normal(size=(k,8))
        expected = max(combinations(range(8),k),key=lambda j:scores[range(k),j].sum())
        assert align(scores)==expected
    with pytest.raises(ValueError):
        read(book(16),np.zeros((8,16)),8)
    with pytest.raises(ValueError):
        read(book(16),np.ones((6,16)),8)


def test_segmentation():
    assert split('  Цена 3.14 рубля.\n\nDr. Smith came.  «Да!»  Тут всё.') == [
        'Цена 3.14 рубля.', 'Dr. Smith came.', '«Да!»', 'Тут всё.']


def test_summary_api():
    pytest.importorskip('pydantic',minversion='2')
    from wassermark.live_mark import MarkError
    from wassermark.live_summary import process, Summary
    source = [f'Вот предложение номер {i}.' for i in range(20)]
    vectors = dict(zip(source,np.eye(20),strict=True))
    enc = SimpleNamespace(encode=vectors.__getitem__)
    data = Summary(source=' '.join(source),bits=8,value='104',text='')
    for blind in (False,True):
        data.blind = blind
        out = process(data,enc)
        parts = split(out['text'])
        assert all(x in source for x in parts) and len(parts)==10
        query = Summary(source='' if blind else data.source,bits=8,value='',
                        blind=blind,text=' '.join(parts if blind else parts[:-1]))
        assert process(query,enc)['value']=='104'
        query.value = '104'
        with pytest.raises(MarkError):
            process(query,enc)
    data.value = '256'
    with pytest.raises(MarkError):
        process(data,enc)


def test_dense_retrieval_and_rejections():
    pytest.importorskip('pydantic',minversion='2')
    from wassermark.live_mark import MarkError
    from wassermark.live_summary import process, Summary
    source = [f'Term{i} is on page {i}.' for i in range(16)]
    def encode(s):
        return np.array([float('Term'+str(i)+' ' in s) for i in range(16)]) / (s.count('Term')**.5)
    enc = SimpleNamespace(encode=encode)
    for dense in (True,False):
        data = Summary(source=' '.join(source),bits=8,value='202',text='',dense=dense)
        out = process(data,enc)
        query = Summary(source=data.source,bits=8,value='',text=out['text'],
                        dense=dense,retelling=not dense)
        assert process(query,enc)['value']=='202'
        query.blind = True
        query.source = ''
        with pytest.raises(MarkError):
            process(query,enc)


def test_drop_mode_needs_no_source_for_reading():
    pytest.importorskip('pydantic',minversion='2')
    from wassermark.live_summary import process, Summary
    from wassermark.live_mark import MarkError
    source = [f'Sentence number {i}.' for i in range(20)]
    vectors = dict(zip(source,np.eye(20),strict=True))
    enc = SimpleNamespace(encode=vectors.__getitem__)
    successes = []
    for value in range(16):
        data = Summary(source=' '.join(source),bits=4,value=str(value),text='',dense=True,blind=True)
        try:
            text = process(data,enc)['text']
        except MarkError:
            continue
        assert 17 <= len(split(text)) <= 19
        actual = process(Summary(source='',bits=4,value='',text=text,blind=True),enc)
        assert actual['value']==str(value)
        successes.append(value)
    assert successes
