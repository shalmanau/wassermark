"""Contract, attestation and negative controls for S96."""
from dataclasses import replace
import os

import pytest

from wassermark import meaning_constructions as mc
from wassermark.meaning_syntax import SyntaxEdit, _Node, _TOKEN


requires_models = pytest.mark.skipif(
    not os.environ.get("WASSERMARK_UDPIPE"), reason="optional local UDPipe 2.5 models"
)


@pytest.mark.parametrize("text", [
    "", "Кратко.", "Дети вернулись. Отец уехал.", "Однако  дети вернулись.",
    "Погода испортилась?", "Он прочёл «рассказ.", "Она (прочла] книгу.",
    "Дети\nиграли в саду.", "В музее </a> табличка.", "Дети " + "играли " * 142 + "тут.",
])
def test_out_of_scope_without_loading(monkeypatch, text):
    monkeypatch.delenv("WASSERMARK_UDPIPE", raising=False)
    assert mc.construction_edits(text) == ()


def test_language_and_model_contract(monkeypatch):
    monkeypatch.delenv("WASSERMARK_UDPIPE", raising=False)
    assert mc.construction_edits("The children arrived home.", "en") == ()
    with pytest.raises(ValueError):
        mc.construction_edits("Die Kinder kamen an.", "de")
    with pytest.raises(RuntimeError, match="WASSERMARK_UDPIPE"):
        mc.construction_edits("Дети вернулись домой.")


@pytest.mark.parametrize("text", [
    "«Заголовок (вложение [ещё одно]) с датой»", "„Внешняя «внутренняя» цитата“",
    "“Английские кавычки”", "‹Одинарные›", "'Прямые одинарные'", '"Прямые двойные"',
])
def test_whole_nested_span_is_frozen(text):
    words = tuple(_TOKEN.findall("Прочли " + text + "."))
    assert mc._frozen(words) == set(range(1, len(words)-1))


def test_unbalanced_protection_fails_closed():
    assert mc._frozen(("(", "«", "а", ")", "»")) is None
    assert mc._frozen(("а", "›")) is None


def test_reparse_uses_occurrences_and_external_governor():
    src = (
        _Node("Дети", "ребёнок", "NOUN", "Case=Nom", 1, "nsubj"),
        _Node("обсуждали", "обсуждать", "VERB", "Tense=Past", -1, "root"),
        _Node("выставку", "выставка", "NOUN", "Case=Acc", 1, "obj"),
    )
    assert mc._outside(src, src, 2, 3, 3)
    changed_role = (replace(src[0], rel="obj"), *src[1:])
    assert not mc._outside(src, changed_role, 2, 3, 3)
    changed_head = (*src[:2], replace(src[2], head=0))
    assert mc._anchors(src, 2, 3) != mc._anchors(changed_head, 2, 3)


def test_reparse_must_succeed(monkeypatch, tmp_path):
    class Reject:
        def parse(self, words):
            if words[0] != "Однако":
                return ()
            return (
                _Node("Однако", "однако", "CCONJ", "_", 2, "cc"),
                _Node("дети", "ребёнок", "NOUN", "Case=Nom", 2, "nsubj"),
                _Node("вернулись", "вернуться", "VERB", "Tense=Past", -1, "root"),
                _Node(".", ".", "PUNCT", "_", 2, "punct"),
            )

    monkeypatch.setattr(mc, "_load", lambda *args: Reject())
    assert mc.construction_edits("Однако дети вернулись.", model_dir=tmp_path) == ()


@requires_models
@pytest.mark.parametrize(("source", "expected"), [
    ("Согласно новому закону, ученики получают учебники.",
     "В соответствии с новым законом, ученики получают учебники."),
    ("В соответствии с договором поставка состоится в мае.",
     "Согласно договору поставка состоится в мае."),
    ("По данным агентства, поезд опоздал на час.", "Согласно данным агентства, поезд опоздал на час."),
    ("Они построили новый мост в 2018 году.", "Они построили новый мост в 2018-м."),
    ("23 января 2018 года завод выпустил новую машину.", "23 января 2018-го завод выпустил новую машину."),
    ("К 2020 году школа откроется.", "К 2020-му школа откроется."),
    ("Он сообщил, что дети вернулись домой.", "Он сообщил о том, что дети вернулись домой."),
    ("Он сообщил о том, что дети вернулись домой.", "Он сообщил, что дети вернулись домой."),
    ("Редактор проверил статью.", "Статья была проверена редактором."),
    ("Новый директор подписал важное постановление.", "Важное постановление было подписано новым директором."),
    ("Москва является столицей России.", "Москва — столица России."),
    ("Она является главным редактором газеты.", "Она — главный редактор газеты."),
    ("Она работает директором музея.", "Она работает в качестве директора музея."),
    ("Она работает в качестве директора музея.", "Она работает директором музея."),
    ("Сотрудники, которые работают в архиве, готовят отчёт.",
     "Сотрудники, работающие в архиве, готовят отчёт."),
    ("Дети, играющие во дворе, пускают воздушного змея.",
     "Дети, которые играют во дворе, пускают воздушного змея."),
    ("Работники, которые не пришли на собрание, проголосовали позже.",
     "Работники, не пришедшие на собрание, проголосовали позже."),
    ("Плотина, построенная в прошлом году, выдержала испытание.",
     "Построенная в прошлом году плотина выдержала испытание."),
    ("В городе, где я жил, появился новый мост.", "В городе, в котором я жил, появился новый мост."),
    ("В городе, в котором я жил, появился новый мост.", "В городе, где я жил, появился новый мост."),
    ("В этом городе живут более 25 человек.", "В этом городе живут более чем 25 человек."),
    ("В парке собралось около 34 человек.", "В парке собралось примерно 34 человека."),
    ("В парке собралось около 13 человек.", "В парке собралось примерно 13 человек."),
    ("На выставку пришло около 25 человек.", "На выставку пришло примерно 25 человек."),
    ("Не менее 200 человек собрались на площади.", "Как минимум 200 человек собрались на площади."),
    ("Она вышла примерно в 10:30.", "Она вышла около 10:30."),
    ("Они приехали, чтобы осмотреть старый мост.", "Они приехали для того, чтобы осмотреть старый мост."),
    ("В результате пожара пострадал дом.", "Вследствие пожара пострадал дом."),
    ("Он вернулся домой, поскольку погода испортилась.", "Он вернулся домой, так как погода испортилась."),
    ("Депутаты приняли закон и утвердили бюджет.", "Депутаты приняли закон, а также утвердили бюджет."),
    ("В настоящее время город закрыт.", "Сейчас город закрыт."),
    ("Выставку посетили студенты, в том числе первокурсники.",
     "Выставку посетили студенты, включая первокурсников."),
])
def test_grammatical_alternations(source, expected):
    edits = mc.construction_edits(source)
    assert expected in {e.text for e in edits}
    assert edits == tuple(sorted(edits, key=lambda e: (e.cost, e.text)))
    assert len({e.text for e in edits}) == len(edits)
    for edit in edits:
        assert isinstance(edit, SyntaxEdit) and edit.kind.startswith("construction-")
        assert edit.text != source and edit.cost > 0
        assert mc._NUMBERS.findall(edit.text) == mc._NUMBERS.findall(source)


@requires_models
@pytest.mark.parametrize("sentence", [
    "В 2018 году рождения сотрудники подали заявление.",
    "На работе я сижу в 2018-м кабинете.",
    "Он считает, что дети вернулись домой.",
    "Он сказал о том, что ему понравилось.",
    "Я знаю, что он сказал.",
    "Он рассказал, что случилось.",
    "Они не только открыли театр, но и построили музей.",
    "Редактор проверил статью, предложив новый заголовок.",
    "Лодку перевернуло волной.",
    "Рукопись была испорчена дождём.",
    "Она не ушла, потому что была занята.",
    "Он пересчитал не более 20 ящиков.",
    "В течение 10 часов может начаться дождь.",
    "Данные, полученные в результате наблюдений, передали комиссии.",
    "Мы пробыли около 2 часов в парке.",
    "Дом стоит около 25 деревьев.",
    "Согласно указу и постановлению, проект закрывают.",
    "Книга, которую я прочёл, лежит на столе.",
    "Он сказал «В 2018 году мы построили мост».",
    "Он сказал 'В 2018 году мы построили мост'.",
])
def test_ambiguous_roles_scopes_and_quotes(sentence):
    assert mc.construction_edits(sentence) == ()


@requires_models
@pytest.mark.parametrize("space", [" ", "\u00a0", "\u202f"])
def test_dates_survive_other_locked_text(space):
    from wassermark.meaning_editor import local_edit
    clause = f"(по данным газеты «В 2004 году. В 2005 году!») он приехал в{space}Москву."
    source = f"В{space}2018{space}году " + clause
    target = f"В{space}2018-м " + clause
    edits = mc.construction_edits(source)
    assert [e.text for e in edits] == [target]
    assert local_edit(source, target, 0, edits[0].kind, edits[0].cost) is not None


@requires_models
def test_two_calendar_edits_are_separate():
    text = "В 1986 году (см. рис. 3) они построили мост, а в 1990 году (см. рис. 4) его снова отремонтировали."
    assert {e.text for e in mc.construction_edits(text)} == {
        text.replace("1986 году", "1986-м"), text.replace("1990 году", "1990-м")
    }


@requires_models
def test_calendar_only_near_initials():
    source = "А. С. Петров открыл музей в 2018 году."
    assert [e.text for e in mc.construction_edits(source)] == [
        "А. С. Петров открыл музей в 2018-м."
    ]


@requires_models
def test_reused_number_group_keeps_its_space():
    source = "Не менее 200\u00a0человек собрались на площади."
    assert "Как минимум 200\u00a0человек собрались на площади." in {
        e.text for e in mc.construction_edits(source)
    }
