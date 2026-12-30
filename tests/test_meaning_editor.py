from wassermark.meaning_editor import _space_view, _restore, sentences, local_edit, grammar
from wassermark.meaning_syntax import SyntaxEdit
from wassermark.meaning_text import apply
import os
import pytest


def test_sentence_offsets_preserve_quoted_text_and_abbreviations():
    s='  Лекция в 2023 году (см. приложение) состоялась.  «Я вернулся. Всё в порядке», — сказал он.\n\nТретья строка.'
    result=list(sentences(s))
    assert len(result)==3
    assert result[0][1].endswith('состоялась.')
    assert result[1][1].startswith('«Я вернулся. Всё')
    assert all(s[a:a+len(t)]==t for a,t in result)


def test_analysis_spaces_are_not_a_channel():
    prefix='Подзаголовок.  '
    source='В  июле  он\u00a0приехал в\u202fМоскву.'
    view,at=_space_view(source)
    proposal=SyntaxEdit('Он в июле приехал в Москву.','order',1.)
    ed,target=_restore(source,view,at,proposal,len(prefix))
    assert apply(prefix+source,[ed])==prefix+target
    assert target=='Он в июле\u00a0приехал в\u202fМоскву.'
    assert not local_edit(source,view,0,'order',1.)
    assert _restore(source,view,at,SyntaxEdit(view,'order',1.),len(prefix)) is None


def test_lock_content_numbers_and_quotes():
    s='На встрече в 1989 году он сказал «доброе утро».'
    for t in (s.replace('1989','1988'),s.replace('утро','время'),s.upper()):
        assert local_edit(s,t,0,'order',1.) is None


@pytest.mark.skipif(not os.environ.get('WASSERMARK_UDPIPE'), reason='optional parser')
def test_real_grammar_years_keep_quotes_and_nonclassical_spaces():
    s='В 1998\u00a0году он опубликовал статью «В 1997 году».'
    proposals=list(grammar(s,0,os.environ['WASSERMARK_UDPIPE'],'ru'))
    assert proposals
    assert all('«В 1997 году»' in p.t and apply(s,[p.edit])==p.t for p in proposals)
    assert any('1998-м' in p.t for p in proposals)


def test_guard_unsupported_order_and_single_dictionary_claims():
    from wassermark.meaning_editor import Proposal,allowed,accept
    from wassermark.meaning_text import Edit
    s='Отличился во время битвы за Днепр.'
    t='За Днепр отличился во время битвы.'
    r=Proposal(s,t,local_edit(s,t,0,'permute-local',1),0,'order',fluency=1.,direct=1.,reverse=.5)
    assert accept(r) and allowed(r) is None
    r=Proposal('Он ушёл.','Он уехал.',Edit(3,7,'уехал',1.,'lex'),0,'lex',
               meta={'q':.8,'syn':1,'shared':0},fluency=1.,direct=1.,reverse=.5)
    assert accept(r) and allowed(r) is None
