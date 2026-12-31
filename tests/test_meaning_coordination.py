"""Regression cases for incomplete and ranked Russian enumerations."""

from collections import Counter
import os
from pathlib import Path

import pytest

from wassermark import meaning_flex as flex
from wassermark.meaning_syntax import _Node
from wassermark.meaning_text import apply, words

_NOM = "Case=Nom|Number=Sing|Gender=Fem"
_ACC = "Case=Acc|Number=Sing|Gender=Fem"
_GEN = "Case=Gen|Number=Sing|Gender=Fem"
_PL = "Case=Nom|Number=Plur"


def _tree(*rows):
    return tuple(
        _Node(word, word.lower(), pos, feats, head, rel) for word, pos, feats, head, rel in rows
    )


def _options(t):
    return list(flex._coords(t, flex._topology(t)[0]))


def test_flat_parse_cannot_recombine_two_pairs():
    # Basic UD can attach all four terms to the same head.
    t = _tree(
        ("Сравнили", "VERB", "Number=Plur", -1, "root"),
        ("свойства", "NOUN", "Case=Acc|Number=Plur", 0, "obj"),
        ("меди", "NOUN", _GEN, 1, "nmod"),
        ("и", "CCONJ", "_", 4, "cc"),
        ("стали", "NOUN", _GEN, 2, "conj"),
        (",", "PUNCT", "_", 6, "punct"),
        ("платины", "NOUN", _GEN, 2, "conj"),
        ("и", "CCONJ", "_", 8, "cc"),
        ("бронзы", "NOUN", _GEN, 2, "conj"),
        (".", "PUNCT", "_", 0, "punct"),
    )
    assert not _options(t)


def test_plural_modifier_cannot_travel_with_one_singular_noun():
    t = _tree(
        ("Привезены", "VERB", "Number=Plur", -1, "root"),
        ("новые", "ADJ", _PL, 2, "amod"),
        ("лодка", "NOUN", _NOM, 0, "nsubj"),
        (",", "PUNCT", "_", 4, "punct"),
        ("палатка", "NOUN", _NOM, 2, "conj"),
        ("и", "CCONJ", "_", 6, "cc"),
        ("печь", "NOUN", _NOM, 2, "conj"),
        (".", "PUNCT", "_", 0, "punct"),
    )
    assert not _options(t)


def test_first_adjective_without_a_noun_is_not_a_free_list_boundary():
    t = _tree(
        ("Выбрали", "VERB", "Number=Plur", -1, "root"),
        ("красную", "ADJ", _ACC, 0, "obj"),
        (",", "PUNCT", "_", 4, "punct"),
        ("синюю", "ADJ", _ACC, 4, "amod"),
        ("краску", "NOUN", _ACC, 1, "conj"),
        (",", "PUNCT", "_", 6, "punct"),
        ("тушь", "NOUN", _ACC, 1, "conj"),
        (".", "PUNCT", "_", 0, "punct"),
    )
    assert not _options(t)


def test_keep_two_distinct_genitives_attached():
    t = _tree(
        ("Проверили", "VERB", "Number=Plur", -1, "root"),
        ("остроту", "NOUN", _ACC, 0, "obj"),
        ("зрения", "NOUN", _GEN, 1, "nmod"),
        ("и", "CCONJ", "_", 4, "cc"),
        ("частоту", "NOUN", _ACC, 1, "conj"),
        ("пульса", "NOUN", _GEN, 4, "nmod"),
        (".", "PUNCT", "_", 0, "punct"),
    )
    assert [o for o, _, _ in _options(t)] == [(0, 4, 5, 3, 1, 2, 6)]
    assert not _options(t[:5] + t[-1:])


def test_repeated_prepositions_stay_attached():
    t = _tree(
        ("Печатали", "VERB", "Number=Plur", -1, "root"),
        ("на", "ADP", "_", 2, "case"),
        ("бумаге", "NOUN", "Case=Loc|Number=Sing", 0, "obl"),
        ("и", "CCONJ", "_", 5, "cc"),
        ("на", "ADP", "_", 5, "case"),
        ("тканях", "NOUN", "Case=Loc|Number=Plur", 2, "conj"),
        (".", "PUNCT", "_", 0, "punct"),
    )
    assert [o for o, _, _ in _options(t)] == [(0, 4, 5, 3, 1, 2, 6)]
    changed = (*t[:4], _Node("в", "в", "ADP", "_", 5, "case"), *t[5:])
    assert not _options(changed)


@pytest.fixture(scope="module")
def resources(tmp_path_factory):
    if not os.environ.get("WASSERMARK_UDPIPE"):
        pytest.skip("optional UDPipe weights")
    tmp = tmp_path_factory.mktemp("coordination")
    (tmp / "parser").symlink_to(
        Path(os.environ["WASSERMARK_UDPIPE"]).resolve(), target_is_directory=True
    )
    return tmp


def _realizations(text, folder):
    return {apply(text, [e]) for e in flex.edits(text, folder) if e.kind.startswith("flex-group-")}


@pytest.mark.parametrize(
    "sentence",
    [
        "В книге сравнивают свойства меди и стали, серебра и золота.",
        "Художник выбрал красную, синюю краску, тушь и гуашь.",
        "На столе лежали новые карандаш, ручка и тетрадь.",
        "В набор вошли походные котелок, ложка, нож и кружка.",
        "Самыми крупными потребителями являются Индия, Китай, Канада и Мексика.",
        "По объёму продаж лидируют Москва, Тверь и Омск.",
        "Они работали в Берлине, Вене и Париже (Франция).",
        "На выставку приехали команды из Сербии, Хорватии, Боснии и Герцеговины.",
        "Компания занимается проектированием и строительством.",
        "Проводилось исследование соотношения цены и качества.",
        "Подписаны пятая и шестая главы.",
        "Они нашли абрикосы и спелые персики.",
        "Он побывал в Москве, Киеве и Минске.",
        "Рудник добывает серебро и золото. Серебро и золото экспортируют.",
    ],
)
def test_risky_sequences_with_real_parser(sentence, resources):
    assert not _realizations(sentence, resources)


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ("Газеты печатали на бересте и на обоях.", "Газеты печатали на обоях и на бересте."),
        ("В саду растут деревья и сирень.", "В саду растут сирень и деревья."),
        ("Там работали учителя и врачи.", "Там работали врачи и учителя."),
        (
            "Врач проверил остроту зрения и частоту пульса.",
            "Врач проверил частоту пульса и остроту зрения.",
        ),
        (
            "Магазин предлагает крупы, консервы и другие продукты.",
            "Магазин предлагает консервы, крупы и другие продукты.",
        ),
    ],
)
def test_expanded_sequences_with_real_parser(source, expected, resources):
    variants = _realizations(source, resources)
    assert variants == {expected}
    assert Counter(words(expected)) == Counter(words(source))


def test_long_alphabetic_name_list_preserves_initials():
    t = _tree(
        ("Работают", "VERB", "Number=Plur", -1, "root"),
        ("Alpha", "PROPN", _NOM, 0, "nsubj"),
        (",", "PUNCT", "_", 3, "punct"),
        ("Beta", "PROPN", _NOM, 1, "conj"),
        (",", "PUNCT", "_", 5, "punct"),
        ("Bravo", "PROPN", _NOM, 1, "conj"),
        (",", "PUNCT", "_", 7, "punct"),
        ("Delta", "PROPN", _NOM, 1, "conj"),
        ("и", "CCONJ", "_", 9, "cc"),
        ("Gamma", "PROPN", _NOM, 1, "conj"),
        (".", "PUNCT", "_", 0, "punct"),
    )
    assert [o for o, _, _ in _options(t)] == [(0, 1, 2, 5, 4, 3, 6, 7, 8, 9, 10)]


def test_keep_shared_modifier_first(monkeypatch):
    t = _tree(
        ("Поступили", "VERB", "Number=Plur", -1, "root"),
        ("новые", "ADJ", _PL, 2, "amod"),
        ("телефоны", "NOUN", _PL, 0, "nsubj"),
        (",", "PUNCT", "_", 4, "punct"),
        ("планшеты", "NOUN", _PL, 2, "conj"),
        ("и", "CCONJ", "_", 6, "cc"),
        ("ноутбуки", "NOUN", _PL, 2, "conj"),
        (".", "PUNCT", "_", 0, "punct"),
    )
    monkeypatch.setattr(flex, "_plural_head", lambda *_: True)
    assert [o for o, _, _ in _options(t)] == [(0, 1, 2, 3, 6, 5, 4, 7)]
