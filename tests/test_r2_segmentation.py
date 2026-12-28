import pytest

from research.qwen7.segmentation import boundaries, finished, frames, trim


def test_abbreviations_and_full_stops():
    text = 'Dr. Yu seeks a U.S. report on item A. See Fig. three. Last fragment'
    assert trim(text)=='Dr. Yu seeks a U.S. report on item A. See Fig. three.'
    assert len(list(boundaries(text)))==1
    assert not finished(text)
    assert finished(trim(text))
    assert trim('A price of 3.14 remains')==''
    assert trim('Dr. Smith left. A fragment')=='Dr. Smith left.'
    assert trim('A price of 3.14 remains...')=='A price of 3.14 remains...'
    assert trim('First proof!” Another?] Tail')=='First proof!” Another?]'
    assert trim('No stop')==''
    assert trim('???')==''
    assert trim('First. Next, e.g. one fragment')=='First.'
    assert trim('First. Next, e.g.')=='First. Next, e.g.'


def test_stop_rule_never_searches_later_than_necessary():
    text = 'One two. Three four five! Other words. No ending'
    assert trim(text,threshold=3)=='One two. Three four five!'
    assert trim(text,threshold=2)=='One two.'
    assert trim(text,threshold=8)=='One two. Three four five! Other words.'
    with pytest.raises(ValueError):
        trim(text,threshold=0)


class Fake:
    def decode(self, ids):
        return 'Many words. And more.' if len(ids)>384 else 'Many words. And \ufffd'


def test_prefix_discards_only_rightmost_broken_byte():
    result = dict(frames(Fake(),list(range(390)),512))
    assert len(result)==5
    assert not result['full'].capped
    assert result['first384'].capped and result['first384'].incomplete_utf8
    assert result['first384'].text=='Many words. And '
    assert result['first384_trim'].text=='Many words.'
    assert result['first384_trim'].removed==1
    assert result['full_trim'].removed==0
    assert len(dict(frames(Fake(),list(range(384)),384)))==3
