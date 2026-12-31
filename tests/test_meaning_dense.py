"""Conservative guards and local integration of the S160 lexical source."""

from dataclasses import replace
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from wassermark import meaning_dense as dense
from wassermark.meaning_syntax import _Node
from wassermark.meaning_text import apply, words

SINGULAR = "Case=Nom|Number=Sing|Gender=Masc"
NOUN = SINGULAR + "|Animacy=Inan"


def bank(support):
    return SimpleNamespace(bi=lambda a, b: support.get((a, b), 0), uni=lambda a: 100)


def variants(tree, support=None):
    return {(r.kind, r.output) for r in dense._rules(tree, bank(support or {}))}


def test_missing_models_and_non_russian_are_noops(tmp_path):
    for text in ("", "This is a new document.", "Этот документ содержит важные выводы."):
        assert dense.edits(text, tmp_path) == []


def test_determiner_requires_agreement_and_external_evidence():
    tree = (
        _Node("Этот", "этот", "DET", SINGULAR, 1, "det"),
        _Node("документ", "документ", "NOUN", NOUN, 2, "nsubj"),
        _Node("составлен", "составить", "VERB", "VerbForm=Part|Voice=Pass", -1, "root"),
    )
    pair = ("данный", "документ")
    assert not variants(tree, {pair: 1})
    assert variants(tree, {pair: 2}) == {("reference", "данный")}
    for bad in (
        replace(tree[1], named=True),
        replace(tree[1], feats=NOUN.replace("Nom", "Dat")),
        replace(tree[1], word="день", lemma="день"),
        replace(tree[1], feats=NOUN.replace("Inan", "Anim")),
    ):
        assert not variants((tree[0], bad, tree[2]), {("данный", bad.word): 30})
    assert not variants(tree, {pair: 2, ("этот", "документ"): 200})


def test_ambiguous_noun_data_never_becomes_a_determiner():
    tree = (
        _Node("Данные", "данный", "DET", "Number=Plur|Case=Nom", 1, "det"),
        _Node(
            "исследования", "исследование", "NOUN", "Number=Plur|Case=Nom|Animacy=Inan", 2, "nsubj"
        ),
        _Node("опубликованы", "опубликовать", "VERB", "", -1, "root"),
    )
    assert not variants(tree, {("эти", "исследования"): 100})


def test_static_country_subject_respects_number_and_name_boundary():
    predicate = _Node("согласились", "согласиться", "VERB", "Tense=Past|Number=Plur", -1, "root")
    subject = _Node("США", "сша", "PROPN", "Case=Nom|Number=Plur", 1, "nsubj", True)
    assert variants((subject, predicate)) == {("country", "Соединённые Штаты")}
    assert not variants((subject, replace(predicate, feats="Tense=Past|Number=Sing")))
    assert not variants((subject, replace(predicate, word="Америки")))
    assert not variants((subject, predicate, replace(subject, rel="obj")))


def test_past_copula_requires_instrumental_and_known_collocation():
    tree = (
        _Node("Он", "он", "PRON", SINGULAR, 2, "nsubj"),
        _Node("был", "быть", "AUX", "Tense=Past", 2, "cop"),
        _Node("руководителем", "руководитель", "NOUN", "Case=Ins|Number=Sing", -1, "root"),
    )
    pair = {("являлся", "руководителем"): 10}
    assert variants(tree, pair) == {("nominal", "являлся")}
    assert not variants(tree, {})
    assert not variants(tree[:2] + (replace(tree[2], feats="Case=Nom|Number=Sing"),), pair)


def test_inclusion_does_not_change_switching_something_on():
    t = (
        _Node("Программа", "программа", "NOUN", NOUN, 1, "nsubj"),
        _Node("включает", "включать", "VERB", "VerbForm=Fin|Tense=Pres", -1, "root"),
        _Node("уроки", "урок", "NOUN", "Number=Plur|Case=Acc|Animacy=Inan", 1, "obj"),
    )
    assert variants(t) == {("components", "включает в себя")}
    assert not variants(t[:2] + (replace(t[2], word="лампы", lemma="лампа"),))
    assert not variants(t + (_Node("автоматически", "автоматически", "ADV", "", 1, "advmod"),))


def test_quote_parenthetical_and_detached_speech_are_untouched(monkeypatch, tmp_path):
    def parse(seq):
        return tuple(
            _Node(w, w.lower(), "NOUN" if w == "год" else "X", "Number=Sing", -1, "root")
            for w in seq
        )

    (tmp_path / dense.sub.FILE).touch()
    (tmp_path / "parser").mkdir()
    (tmp_path / "parser" / "russian-syntagrus.udpipe").touch()
    monkeypatch.setattr(dense, "_load", lambda *_: SimpleNamespace(parse=parse))
    monkeypatch.setattr(dense.sub, "_load", lambda *_: bank({}))
    phrase = "Он уехал год назад."
    (e,) = dense.edits(phrase, tmp_path)
    assert apply(phrase, [e]) == "Он уехал год тому назад."
    assert words(phrase[e.start : e.end]) != words(e.text)
    for protected in (
        "«Он уехал год назад».",
        "История (он уехал год назад) закончилась.",
        "Автор пишет:\n" + phrase,
        "— " + phrase,
    ):
        assert not dense.edits(protected, tmp_path)


@pytest.fixture(scope="module")
def runtime():
    path = os.getenv("WASSERMARK_RUNTIME")
    if not path or not (Path(path) / dense.sub.FILE).is_file():
        pytest.skip("Set WASSERMARK_RUNTIME to a prepared S154-L folder")
    return Path(path)


@pytest.mark.parametrize(
    ("text", "before", "after"),
    [
        ("Этот документ содержит важные выводы.", "Этот", "Данный"),
        ("В парке было 12 зданий.", "было", "насчитывалось"),
        ("Основная причина заключалась в нехватке средств.", "Основная", "Главная"),
        ("По результатам опроса мы изменили расписание.", "результатам", "итогам"),
        ("США приняли документ в первом чтении.", "США", "Соединённые Штаты"),
        ("С 2010 года завод выпускает запчасти.", "С", "Начиная с"),
        ("Храм находился в центре города.", "находился", "располагался"),
        (
            "Программа включает процедуры сортировки, слияния и поиска.",
            "включает",
            "включает в себя",
        ),
        ("Он получил 15 % от общей стоимости.", "15 % от общей", "15 % общей"),
        ("Он получил 15% стоимости заказа.", "15% стоимости", "15% от стоимости"),
        ("Несмотря на то, что поезд ушёл, они остались ждать.", "Несмотря на то, что", "Хотя"),
    ],
)
def test_local_runtime_preserves_offsets(runtime, text, before, after):
    edits = dense.edits(text, runtime)
    assert any((text[e.start : e.end], e.text) == (before, after) for e in edits)
    assert all(
        words(text[e.start : e.end]) != words(e.text) and e.kind.startswith("dense-") for e in edits
    )


@pytest.mark.parametrize(
    ("text", "forbidden"),
    [
        ("Школа находилась на грани закрытия.", "располагалась"),
        ("Храм находился в ведении реставраторов.", "располагался"),
        ("Этот день выдался суматошным.", "данный"),
        ("Ранее была дана краткая характеристика этого документа.", "данного"),
        ("После войны люди ещё долго голодали.", "по окончании"),
        ("Директор был его другом.", "являлся"),
        ("У меня было 3 дома.", "насчитывалось"),
        ("Утром он сделал шаг назад.", "тому"),
        ("Недалеко от истины оказался мой коллега.", "неподалеку"),
        ("Система включает резервные двигатели автоматически.", "в себя"),
        ("Программа включает электрические двигатели.", "в себя"),
        ("Торговый представитель СССР отправился в США.", "союз"),
        ("Посольство Японии в США передало депешу.", "штат"),
        ("Программу создавали в Соединённых Штатах. Она вышла в США.", "штат"),
        ("Гражданская жена писателя отказалась отвечать журналистам.", "супруга"),
        ("Он был главным редактором.", "основным"),
        ("Игрок остался в основном составе команды.", "главном"),
        ("Шубы из овчины и тулупы были в наличии.", "и из"),
        ("Он получил 13% населения страны.", "от населения"),
        ("Во вновь построенном доме разместили музей.", "снова"),
        ("Цена выросла на 8% от начальной стоимости.", "8% начальной"),
        ("Он искал ключи всюду. Повсюду были разбросаны книги.", "повсюду"),
        ("Завершив обучение, Иван ушёл. Закончив работу, Пётр вернулся.", "закончив"),
        ("Он обещал частичную или даже полную компенсацию.", "либо"),
        ("Он решил данное здание продать зимой.", "это"),
    ],
)
def test_local_runtime_rejects_ambiguous_contexts(runtime, text, forbidden):
    assert not any(forbidden in e.text.lower() for e in dense.edits(text, runtime))
