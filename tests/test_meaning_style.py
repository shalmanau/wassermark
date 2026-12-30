from wassermark.meaning_style import conflict,filtered,guarded,surface
from wassermark.meaning_text import Edit,Encoded,apply
import re


def test_stop_date_chains_and_abbreviations_before_names():
    s='В 2011 году открыли первый. В 2012 году открыли второй. В 2013 году начали третий.\nВ 2004 году Загорске.'
    edits=[Edit(*m.span(),'2020-м',1.,'construction-year-case') for m in re.finditer(r'\d{4} году',s)]
    assert not surface(s,edits)
    assert len(surface(s[:23],edits[:1]))==1


def test_no_mixing_semantic_adjectives_or_two_temporal_phrases():
    s='Он увидел старинные вещи.'
    assert not filtered(s,[Edit(10,19,'старые',2.,'lex'),Edit(3,10,'другое',2.,'frames-swap')])


def test_pronoun_repetition_and_retry_without_changing_original():
    s='Уехал к морю. Плыл всю ночь. Вернулся на рассвете.'
    edits=[Edit(*m.span(),'Он '+m.group().lower(),1.,'subject_pronoun')
           for m in re.finditer(r'Уехал|Плыл|Вернулся',s)]
    def write(bank):
        return Encoded(apply(s,bank),tuple(bank),False,15)
    assert conflict(s,write(edits))==edits[1]
    result=guarded(s,edits,write)
    assert result.text=='Он уехал к морю. Плыл всю ночь. Он вернулся на рассвете.'
    assert s.startswith('Уехал')


def test_do_not_introduce_a_second_subject_after_a_noun_or_reorder_for_emphasis():
    s='В 4:25 уровень воды достиг нижней отметки. Упал ещё немного.'
    a=s.index('достиг')
    b=s.index('Упал')
    bad=Edit(a,a+6,'он достиг',1.,'subject_pronoun')
    ok=Edit(b,b+4,'Он упал',1.,'subject_pronoun')
    assert surface(s,[bad,ok])==[ok]
    assert not surface('Он дважды позвонил.',[Edit(0,18,'Дважды он позвонил',1.,'subject_pronoun')])


def test_preserve_block_quotation_and_time_scope_and_new_connector_repetition():
    s='Свидетель писал:\n\nЛюди звали, но он не слышал.\nВ 4:30 растущая река разлилась.'
    a=s.index('но он')
    b=s.index('В 4:30')
    assert not surface(s,[Edit(a,a+2,'однако',1.,'construction-adversative'),
                          Edit(b,b+20,'Река, в 4:30 растущая',2.,'construction-part-after')])
    s='Он обещал приехать. Однако шёл снег, но вечер был тёплым.'
    i=s.index('но вечер')
    assert not surface(s,[Edit(i,i+2,'однако',1.,'construction-local-adversative')])
    s='С радостью сообщаю, что мы приехали.'
    assert not surface(s,[Edit(11,18,'сообщаю о том',1.,'construction-complement-full')])
