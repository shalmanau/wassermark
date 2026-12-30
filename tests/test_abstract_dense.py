"""S85 codebook and recipient checks without text models."""
import numpy as np
import pytest

from wassermark.abstract_dense import codebook, read


def test_table_edges():
    for n in (11, 16, 32):
        source = [f"An ordinary sentence number {i}." for i in range(n)]
        book = codebook(source)
        assert len(set(book)) == len(book) == 256
        assert codebook(source) == book
        for ids in book:
            assert ids[0] == 0 and n-4 <= len(ids) < n
            assert tuple(sorted(set(ids))) == ids and ids[-1] < n


def test_clean_reads_and_minor_noise():
    n = 16
    source = [f"A complete thought {i}." for i in range(n)]
    source[5] = '“A longer quote starts here.'
    source[6] = 'It ends here.”'
    book = codebook(source)
    assert all((5 in ids) == (6 in ids) for ids in book)
    rng = np.random.default_rng(2027)
    for value in (0, 7, 64, 128, 239, 255):
        m = np.eye(n)[list(book[value])]
        assert read(book,m) == value
        assert read(book,.75*m + rng.normal(0,.05,m.shape)) == value
        assert read(book,np.insert(m,2,0.,axis=0)) == value


def test_errors_and_ambiguous():
    for n in (10, 33):
        with pytest.raises(ValueError):
            codebook(['X.']*n)
    book = codebook(['X.']*16)
    for scores in (np.ones((14,16)), np.zeros((14,16)), np.zeros((4,16)),
                   np.full((14,16),np.nan), np.ones((14,)), np.ones((14,15))):
        with pytest.raises(ValueError):
            read(book,scores)
