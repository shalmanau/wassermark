"""Contract checks for the local Russian attribution editor."""

from collections import Counter
from dataclasses import replace
import os
from pathlib import Path
import re

import pytest

from wassermark import meaning_attribution as attribution
from wassermark.meaning_native import _protected_blocks, prepare
from wassermark.meaning_syntax import _Node
from wassermark.meaning_text import apply, words


def _install(monkeypatch, *trees):
    mapping = {tuple(n.word for n in tree): tree for tree in trees}

    class Parser:
        def parse(self, tokens):
            return mapping.get(tokens, ())

    monkeypatch.setattr(attribution, "_load", lambda *_: Parser())


def _opinion():
    return (
        _Node("По", "по", "ADP", "_", 2, "case"),
        _Node("её", "её", "DET", "_", 2, "det"),
        _Node("мнению", "мнение", "NOUN", "Case=Dat", 5, "parataxis"),
        _Node(",", ",", "PUNCT", "_", 2, "punct"),
        _Node("план", "план", "NOUN", "Case=Nom", 5, "nsubj"),
        _Node("сработает", "сработать", "VERB", "VerbForm=Fin", -1, "root"),
        _Node(".", ".", "PUNCT", "_", 5, "punct"),
    )


def _report():
    return (
        _Node("Как", "как", "SCONJ", "_", 1, "mark"),
        _Node("отметил", "отметить", "VERB", "Mood=Ind|VerbForm=Fin", 6, "parataxis"),
        _Node("министр", "министр", "NOUN", "Case=Nom", 1, "nsubj"),
        _Node(",", ",", "PUNCT", "_", 1, "punct"),
        _Node("цена", "цена", "NOUN", "Case=Nom", 6, "nsubj"),
        _Node("товара", "товар", "NOUN", "Case=Gen", 4, "nmod"),
        _Node("выросла", "вырасти", "VERB", "VerbForm=Fin", -1, "root"),
        _Node(".", ".", "PUNCT", "_", 6, "punct"),
    )


def _options(text, folder):
    edits = attribution.edits(text, folder)
    blocked = _protected_blocks(text)
    assert edits == attribution.edits(text, folder)
    assert len(prepare(text, edits, compose=False)) == len(edits)
    for e in edits:
        assert e.kind.startswith("attribution-") and e.cost > 0
        assert not any(blocked[e.start : e.end])
        original = text[e.start : e.end]
        assert words(original) != words(e.text)
        assert re.findall(r"\d+", original) == re.findall(r"\d+", e.text)
    return {apply(text, [e]) for e in edits}


def test_complete_report_and_subject_keep_their_words(monkeypatch, tmp_path):
    tree = _report()
    _install(monkeypatch, tree)
    prefix = "Отчёт за июнь.\n\n"
    text = prefix + "Как отметил министр, цена товара выросла."
    other = prefix + "Цена товара, как отметил министр, выросла."
    assert _options(text, tmp_path) == {other}
    assert Counter(words(text)) == Counter(words(other))
    for k, attrs in (
        (1, {"rel": "advcl"}),
        (2, {"feats": "Case=Acc"}),
        (4, {"rel": "obj"}),
        (5, {"rel": "conj"}),
    ):
        _install(monkeypatch, tree[:k] + (replace(tree[k], **attrs),) + tree[k + 1 :])
        assert not attribution.edits(text, tmp_path)


def test_parenthetical_possessor_and_spacing(monkeypatch, tmp_path):
    tree = _opinion()
    _install(monkeypatch, tree)
    text = "По её мнению, план сработает."
    assert _options(text, tmp_path) == {
        "На её взгляд, план сработает.",
        "С её точки зрения, план сработает.",
    }
    for gap in ("  ", "\u00a0", "\t"):
        assert not attribution.edits(text.replace(" ", gap, 1), tmp_path)
    for k, rel in ((1, "nmod"), (2, "obl")):
        _install(monkeypatch, tree[:k] + (replace(tree[k], rel=rel),) + tree[k + 1 :])
        assert not attribution.edits(text, tmp_path)


def test_quotes_speaker_blocks_and_unmatched_delimiters(monkeypatch, tmp_path):
    _install(monkeypatch, _opinion())
    sentence = "По её мнению, план сработает."
    for source in (
        f"«Договор подписан. {sentence} Начинаем».",
        f"Он отметил:\n{sentence}",
        f"Ответ: Вопрос решён. {sentence}",
        f"— Всё готово. {sentence}",
        f"Он написал: «Первая строка.\n{sentence}\nПоследняя строка».",
        f"Источники\n{sentence}",
        f"«Первая строка.\n{sentence}",
    ):
        assert not attribution.edits(source, tmp_path)
    assert (
        len(attribution.edits(f"Есть два цвета: синий и белый. {sentence}", tmp_path))
        == 2
    )


def test_acronym_requires_case_evidence(monkeypatch, tmp_path):
    t = (
        _Node("СМИ", "сми", "NOUN", "Number=Plur|Case=Nom", 1, "nsubj"),
        _Node("сообщили", "сообщить", "VERB", "Number=Plur|VerbForm=Fin", -1, "root"),
        _Node("новость", "новость", "NOUN", "Number=Sing|Case=Acc", 1, "obj"),
        _Node(".", ".", "PUNCT", "_", 1, "punct"),
    )
    _install(monkeypatch, t)
    source = "СМИ сообщили новость."
    assert _options(source, tmp_path) == {
        "Средства массовой информации сообщили новость."
    }
    _install(monkeypatch, (replace(t[0], feats="Case=Gen|Number=Plur"),) + t[1:])
    assert not attribution.edits(source, tmp_path)


def test_english_does_not_load_the_parser(monkeypatch, tmp_path):
    monkeypatch.setattr(
        attribution, "_load", lambda *_: pytest.fail("Unexpected parser call")
    )
    assert not attribution.edits(
        "According to the agency, the park is closed.", tmp_path
    )


@pytest.fixture(scope="module")
def studio(tmp_path_factory):
    if not os.environ.get("WASSERMARK_UDPIPE"):
        pytest.skip("optional local UDPipe weights")
    folder = tmp_path_factory.mktemp("attribution")
    (folder / "parser").symlink_to(
        Path(os.environ["WASSERMARK_UDPIPE"]).resolve(), target_is_directory=True
    )
    return folder


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        (
            "Как сообщил Иванов, сотрудники вернулись утром.",
            "Сотрудники, как сообщил Иванов, вернулись утром.",
        ),
        (
            "Цена бензина снизилась, сообщает агентство.",
            "Цена бензина снизилась, как сообщает агентство.",
        ),
        (
            "Он сообщил, что встреча состоялась.",
            "Он сообщил о том, что встреча состоялась.",
        ),
        (
            "Он настаивал на том, что условия изменились.",
            "Он настаивал, что условия изменились.",
        ),
        (
            "По мнению экспертов, цены вырастут.",
            "С точки зрения экспертов, цены вырастут.",
        ),
        (
            "Организаторы выразили надежду на то, что переговоры завершатся завтра.",
            "Организаторы выразили надежду, что переговоры завершатся завтра.",
        ),
        (
            "В заявлении выражалась надежда, что условия изменятся.",
            "В заявлении выражалась надежда на то, что условия изменятся.",
        ),
        (
            "Учёные пришли к выводу, что планета пригодна для жизни.",
            "Учёные пришли к выводу о том, что планета пригодна для жизни.",
        ),
        ("Скорее всего, он опоздает.", "Вероятнее всего, он опоздает."),
        (
            "Сообщается, что переговоры завершились.",
            "Как сообщается, переговоры завершились.",
        ),
        (
            "В документе говорится, что тарифы вырастут.",
            "Как говорится в документе, тарифы вырастут.",
        ),
        (
            "По словам директора, в школе открылся кружок.",
            "В школе, по словам директора, открылся кружок.",
        ),
        (
            "Как сообщил Иванов, в 2024 году компания получила прибыль.",
            "В 2024 году, как сообщил Иванов, компания получила прибыль.",
        ),
        (
            "Гендиректор компании сообщил о переносе встречи.",
            "Генеральный директор компании сообщил о переносе встречи.",
        ),
        (
            "Письмо отправили гендиректору завода.",
            "Письмо отправили генеральному директору завода.",
        ),
        (
            "Генеральный директор завода встретился с сотрудниками.",
            "Гендиректор завода встретился с сотрудниками.",
        ),
        (
            "Замдиректора школы объявил об открытии кружка.",
            "Заместитель директора школы объявил об открытии кружка.",
        ),
        (
            "В соцсетях опубликовали фотографии.",
            "В социальных сетях опубликовали фотографии.",
        ),
        (
            "Меры господдержки продлят до осени.",
            "Меры государственной поддержки продлят до осени.",
        ),
        (
            "Платить зарплату разрешили дважды в месяц.",
            "Платить заработную плату разрешили дважды в месяц.",
        ),
        (
            "Премьер выступил на заседании правительства.",
            "Премьер-министр выступил на заседании правительства.",
        ),
        (
            "В зарубежных СМИ появились фотографии.",
            "В зарубежных средствах массовой информации появились фотографии.",
        ),
        (
            "Ряд СМИ считает это заявление преждевременным.",
            "Ряд средств массовой информации считает это заявление преждевременным.",
        ),
        (
            "Слова экс-министра вызвали интерес.",
            "Слова бывшего министра вызвали интерес.",
        ),
        (
            "Бывшего президента пригласили на открытие.",
            "Экс-президента пригласили на открытие.",
        ),
        ("В лаборатории имеется запас воды.", "В лаборатории есть запас воды."),
        (
            "Эта мера действует как минимум до пятницы.",
            "Эта мера действует по меньшей мере до пятницы.",
        ),
        ("Это значит, что поезд ушёл.", "Это означает, что поезд ушёл."),
        ("К слову, поезд ушёл вчера.", "Кстати, поезд ушёл вчера."),
        ("То есть поезд ушёл вчера.", "Иными словами, поезд ушёл вчера."),
        (
            "Если дождь закончится, мы пойдём гулять.",
            "Если дождь закончится, то мы пойдём гулять.",
        ),
        (
            "Кроме того, компания приобрела завод.",
            "К тому же компания приобрела завод.",
        ),
        (
            "За проект проголосовали более 70% участников.",
            "За проект проголосовали свыше 70% участников.",
        ),
        (
            "Расходы составили порядка 20 млн рублей.",
            "Расходы составили около 20 млн рублей.",
        ),
        (
            "По сравнению с прошлым годом расходы выросли.",
            "В сравнении с прошлым годом расходы выросли.",
        ),
        (
            "Несмотря на то, что поезд ушёл, гости остались на вокзале.",
            "Хотя поезд ушёл, гости остались на вокзале.",
        ),
    ],
)
def test_local_parser_examples(studio, source, expected):
    assert expected in _options(source, studio)


def test_preserve_pronoun_conjunction_boundary(studio):
    source = "Он сообщил, что встреча состоялась."
    options = attribution.edits(source, studio)
    assert [source[e.start : e.end] for e in options] == ["сообщил, что встреча"]
    assert options[0].text == "сообщил о том, что встреча"


def test_title_outside_direct_quote(studio):
    prefix = "«Скорее всего, всё получится», — сообщил "
    source = prefix + "директор школы Иван Иванов."
    assert _options(source, studio) == {prefix + "Иван Иванов, директор школы."}


@pytest.mark.parametrize(
    "source",
    [
        "Несмотря на то, что они предложили, он отказался.",
        "Несмотря на то, что предложили коллеги, он отказался.",
        "Несмотря на то, что посетители хотели купить, продавец ушёл.",
        "Несмотря на то, что ему сказали, он отказался бежать.",
        "Он рассказал, что я должен принести.",
        "Он рассказал, что я хочу купить.",
        "К тому же нельзя дважды привыкнуть.",
        "К тому же он вернулся лишь в старости.",
        "В отчете говорится о том, что они построили.",
        "Его надежда, что погода улучшится, не оправдалась.",
        "Дождь закончился, дорога высохла, сообщил синоптик.",
        "Утро было холодным, на улице шёл снег, сообщил синоптик.",
        "Он говорит, что всё кончено.",
        "Сестра сказала, что теперь она понимает.",
        "Сообщается, что надо купить.",
        "Известно, что снег уже выпал.",
        "Премьера спектакля в театре перенесена.",
        "Премьер театра встретился с премьер-министром страны.",
        "Премьер выступил в парламенте.",
        "Должность премьер-министра стала вакантной.",
        "У замдиректора школы взяли интервью.",
        "Исполняющий обязанности генерального директора подал в отставку.",
        "Зарплаты повысят в июне.",
        "Он прочитал заметку «Гендиректор на заводе».",
        "СМИ сегодня сообщили о новом проекте.",
        "СМИ распространили информацию о забеге.",
        "Директор не заявил, что работы закончились.",
        "Директор только заявил, что работы закончились.",
        "Родители думают, что экзамен прошёл легко.",
        "Иван сказал, что он выбрал.",
        "Он сказал, что будут делать дети.",
        "По словам директора, праздник отменили.",
        "По версии следствия, двери были закрыты.",
        "К тому же врачу обратилась и сестра.",
        "К тому же он привык ещё в детстве.",
        "На его взгляд, обращённый к матери, никто не ответил.",
        "Кроме того, что он уехал, ничего не известно.",
        "Кроме того, о чём я рассказал, ничего не произошло.",
        "Прокурор сообщил, что пресс-служба заявила о победе.",
        "В письме сообщается: По его мнению, производители нарастят выпуск.",
        "Бывший город изменился до неузнаваемости.",
        "Экс-глава ведомства сообщила об итогах.",
        "Уже бывший президент дал интервью.",
        "Председатель правления Иван Иванов и его заместитель объявили о закрытии.",
        "Директор школы Иван выступил первым.",
        "Не директор школы Иван Иванов открыл олимпиаду.",
        "Если северная группа не ждала помощи, то южная рассчитывала на неё.",
        "Если дождь закончится, то самое дерево окажется на солнце.",
        "Если дождь закончится, то, что мы видели, исчезнет.",
        "Избиратели отдали не более 70% голосов.",
        "На этом месте имеется в виду другое.",
    ],
)
def test_local_parser_refusals(studio, source):
    assert not attribution.edits(source, studio)
