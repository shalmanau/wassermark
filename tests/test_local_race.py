"""One-way and two-way detection after replacing visible words in P8d."""
from types import SimpleNamespace
import numpy as np
import pytest

from wassermark.projected_race import ProjectedRace, compete, next_codes
from wassermark.local_race import BOS, VOCAB, LocalRace


class Tokenizer:
    def encode(self, text, **_):
        return SimpleNamespace(ids=[ord(c) for c in text])
    def decode(self, ids, **_):
        return ''.join(chr(i) for i in ids)


def test_address_and_membership_are_consistent():
    reader = LocalRace(Tokenizer(), bytes(32))
    ids = [42, 42, 11, 42, 0, 0, 14]
    rows = reader.addresses(ids)
    assert rows == [(BOS, 0), (42, 0), (42, 1), (11, 0), (42, 2), (0, 0), (0, 1)]
    assert rows == [reader.address(ids[:i]) for i in range(len(ids))]
    assert reader.matches(ids, dict(zip(rows, ids))) == len(ids)
    assert reader.matches(ids[1:], dict(zip(rows, ids))) < len(ids)
    assert len({reader.uniform(row, 0) for row in rows}) == len(ids)
    assert reader.uniform((BOS, 0), 42) != ProjectedRace(Tokenizer(), bytes(32)).uniform(0, 42)


@pytest.mark.parametrize('address, token', [
    ((BOS, 1), 0), ((VOCAB, 0), 0), ((0, 0), VOCAB), ((0, -1), 0),
    ((0, 2**32), 0), ((BOS, 0), -1)])
def test_bad_row_rejected(address, token):
    reader = LocalRace(Tokenizer(), bytes(32))
    with pytest.raises(ValueError):
        reader.uniform(address, token)


def test_single_edit_recovers_suffix_after_last_new_symbol():
    before = [10, 11, 12, 13, 14, 14, 13, 21, 22]
    after = [10, 11, 7, 8, 9, 13, 14, 14, 13, 21, 22]
    counter = LocalRace(Tokenizer(), bytes(32))
    seen = dict(zip(counter.addresses(before), before))
    assert counter.matches(after, seen) == len(before)-2
    assert ProjectedRace(Tokenizer(), bytes(32)).matches(after, dict(enumerate(before))) < len(before)-2


@pytest.mark.parametrize('bit', [0, 1, None])
def test_direct_class_race_and_retyping(bit):
    reader = LocalRace(Tokenizer(), np.random.default_rng(42).bytes(32))
    used, seen, text = set(), {}, ''
    rng = np.random.default_rng(5)
    candidates = [ord(c) for c in 'abcdefgh']
    p = np.ones(8)/8
    for _ in range(12):
        if text:
            text += ' '
        for _ in range(5):
            prefix = [ord(c) for c in text]
            address, codes = next_codes(reader, prefix, candidates)
            j, win = compete(p, codes, address, bit, reader, used, rng)
            # In this character tokenizer all first letters after a space
            # add that same space as the first canonical extension.
            if text.endswith(' '):
                assert win is None and set(codes) == {ord(' ')}
            else:
                assert candidates[j] == win
                seen[address] = win
            text += chr(candidates[j])
    assert reader.matches(reader.ids(text), seen) == len(seen) == 49
    tested = reader.detect(text)
    assert tested['guess'] == (1 if bit is None else bit)
    assert tested['p'] < .001
    assert tested == reader.detect(text.upper().replace(' ', ' , !!  '))
    assert reader.detect('здесь лишь три')['p'] == 1.
