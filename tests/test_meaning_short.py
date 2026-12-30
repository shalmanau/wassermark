"""One sign is an optional channel, not a way to weaken the standard test."""
import re
import pytest

from wassermark.meaning_short import ALPHABET,WIDTH,short_value,supported,tentative,write_short
from wassermark.meaning_text import Edit,decode,encode,words


TEXT=" ".join(f"Вчера после отчёта {i} работа поступила в редакцию." for i in range(27))
EDITS=[Edit(*found.span(),'заявка') for found in re.finditer('работа',TEXT)]


def test_each_symbol_has_representation_and_ordinary_spelling():
    assert len(set(ALPHABET))==128
    assert not any(supported(c) for c in ('!', 'aa','Ёя','∑',None,'',' '))
    for i,letter in enumerate(ALPHABET):
        assert supported(letter)
        assert short_value(i<<7) is None
        assert short_value((i<<7)+1)==letter
        assert short_value((i<<7)+3) is None
    # Width 14 provides an exact message and a disjoint check for every
    # symbol. Keep the fixtures independent of natural-language ranking.
    bank=EDITS[:17]
    for letter in ALPHABET:
        q=write_short(TEXT,letter,bank)
        assert q and q.width==WIDTH and q.edits and not q.protected
        assert words(q.text)!=words(TEXT)
        assert decode(q.text) is None
        assert tentative(q.text.upper().replace(" ","  "))==letter
    assert not write_short(TEXT,'3',[])
    assert not write_short(TEXT,'ab',EDITS)


def test_normal_has_priority_and_cannot_be_a_tentative_answer():
    packet=encode(TEXT,"Я",EDITS)
    assert packet and not tentative(packet.text)
    assert decode(packet.text).message=='Я'


def test_http_never_turns_an_uncertain_match_into_a_confirmed_one():
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient
    from wassermark.meaning_app import app_for
    class Writer:
        def hide(self,text,message,*,short=False):
            return write_short(text,message,EDITS)
    c=TestClient(app_for(Writer()),headers={'X-Wassermark':'1'})
    def hide(**options):
        return c.post('/api/hide',json=dict(text=TEXT,**options))
    for obj in (dict(short=True,max_bits=16),dict(short="1"),dict(short=1)):
        assert hide(message='Б',**obj).status_code==400
    assert not hide(message='Я').json()['ok']
    assert not hide(short=True,message='мы').json()['ok']
    written=hide(short=True,message='Ё').json()
    assert written['ok'] and written['short'] and not written['protected']
    read=c.post('/api/reveal',json=dict(text=written['text'])).json()
    assert not read['ok'] and read['possible']=='Ё' and 'message' not in read
    assert c.post('/api/reveal',json=dict(text=written['text'],short=True)).status_code==400
