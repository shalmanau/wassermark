"""Contract checks for word-preserving phrase movement in Russian."""

from collections import Counter
from dataclasses import replace
import os
from pathlib import Path

import pytest

from wassermark import meaning_flex as flex
from wassermark.meaning_syntax import _Node
from wassermark.meaning_text import apply, estimate, words


def _example():
    return (
        _Node("В", "в", "ADP", "_", 2, "case"),
        _Node("2020", "2020", "NUM", "_", 2, "nummod"),
        _Node("году", "год", "NOUN", "Case=Loc|Number=Sing", 4, "obl"),
        _Node("студенты", "студент", "NOUN", "Case=Nom|Number=Plur", 4, "nsubj"),
        _Node("открыли", "открыть", "VERB", "Number=Plur|Tense=Past|VerbForm=Fin", -1, "root"),
        _Node("мастерскую", "мастерская", "NOUN", "Case=Acc|Number=Sing", 4, "obj"),
        _Node(".", ".", "PUNCT", "_", 4, "punct"),
    )


def _enumeration():
    return (
        _Node("Она", "она", "PRON", "Case=Nom|Number=Sing|Gender=Fem", 1, "nsubj"),
        _Node("купила", "купить", "VERB", "Number=Sing|Gender=Fem|VerbForm=Fin", -1, "root"),
        _Node("чай", "чай", "NOUN", "Case=Acc|Number=Sing", 1, "obj"),
        _Node(",", ",", "PUNCT", "_", 4, "punct"),
        _Node("кофе", "кофе", "NOUN", "Case=Acc|Number=Sing", 2, "conj"),
        _Node("и", "и", "CCONJ", "_", 6, "cc"),
        _Node("какао", "какао", "NOUN", "Case=Acc|Number=Sing", 2, "conj"),
        _Node(".", ".", "PUNCT", "_", 1, "punct"),
    )


def _install(monkeypatch, *trees):
    mapping = {tuple(n.word for n in tree): tree for tree in trees}

    class Parser:
        def parse(self, tokens):
            return mapping.get(tokens, ())

    monkeypatch.setattr(flex, "_load", lambda *args: Parser())


def test_complete_frame_alternatives_and_offsets(monkeypatch, tmp_path):
    _install(monkeypatch, _example())
    stem = "Заголовок.\n\n"
    text = stem + "В 2020 году студенты открыли мастерскую."
    options = flex.edits(text, tmp_path)
    assert all(x.start >= len(stem) and x.cost > 0 and x.kind.startswith("flex-") for x in options)
    assert {apply(text, [x]) for x in options} == {
        stem + "Студенты в 2020 году открыли мастерскую.",
        stem + "Студенты открыли в 2020 году мастерскую.",
        stem + "Студенты открыли мастерскую в 2020 году.",
    }
    assert estimate(text, options) == pytest.approx(2)


def test_wrong_case_or_agreement_blocks_subject(monkeypatch, tmp_path):
    base = _example()
    for data in ("Case=Acc|Number=Plur", "Case=Nom|Number=Sing"):
        _install(monkeypatch, base[:3] + (replace(base[3], feats=data),) + base[4:])
        assert not flex.edits("В 2020 году студенты открыли мастерскую.", tmp_path)


def test_parallel_words_change_adjacency_only(monkeypatch, tmp_path):
    _install(monkeypatch, _enumeration())
    text = "Она купила чай, кофе и какао."
    options = flex.edits(text, tmp_path)
    realized = {apply(text, [e]) for e in options}
    assert len(realized) == len(options) == 5
    assert "Она купила какао, чай и кофе." in realized
    for other in realized:
        assert Counter(words(text)) == Counter(words(other))
        assert other.count(",") == 1 and other.endswith(".")
        assert words(text) != words(other)


def test_linked_list_and_range_are_not_free():
    t = _enumeration()
    for tag in ("затем", "соответственно", "последние", "первый"):
        risky = (*t[:-1], replace(t[-1], word=tag))
        fan, _ = flex._topology(risky)
        assert not list(flex._coords(risky, fan))
    data = _example()
    year = replace(data[1], word="2021")
    dash = replace(data[-1], word="—")
    span = data[:2] + (dash, year) + data[2:]
    assert flex._calendar(span, 0) is None
    assert flex._calendar(data, 0) == (3, "date")


def test_no_edits_inside_multisentence_quote(monkeypatch, tmp_path):
    _install(monkeypatch, _example())
    source = "Он писал: «Вот что происходило. В 2020 году студенты открыли мастерскую. Это было весной»."
    assert not flex.edits(source, tmp_path)


def test_skip_without_russian(monkeypatch, tmp_path):
    monkeypatch.setattr(flex, "_load", lambda *_: pytest.fail("Unexpected parser call"))
    assert not flex.edits("No local model should be loaded on an English article.", tmp_path)


@pytest.mark.skipif(not os.environ.get("WASSERMARK_UDPIPE"), reason="optional UDPipe weights")
def test_real_parser_contract(monkeypatch, tmp_path):
    folder = Path(os.environ["WASSERMARK_UDPIPE"])
    (tmp_path / "parser").symlink_to(folder.resolve(), target_is_directory=True)
    text = "В 2010 году компания открыла офис. Они выращивали рожь, пшеницу и овёс."
    options = flex.edits(text, tmp_path)
    assert any(e.kind == "flex-time-subject-date" for e in options)
    assert any(e.kind.startswith("flex-group") for e in options)
    assert options == flex.edits(text, tmp_path)
    for e in options:
        other = apply(text, [e])
        assert words(text) != words(other)
        assert Counter(words(text)) == Counter(words(other))
        assert "2010" in other
    for risky in (
        "В 1901—1902 годах писатель учился в школе.",
        "«В 2010 году компания открыла офис».",
        "Он посетил Осло и Токио.",
        "В отчете указаны активы и обязательства. Их суммы равны соответственно 3 и 4 миллионам.",
        "Большой театр открылся в 2020 году.",
    ):
        assert not flex.edits(risky, tmp_path)

    # Chronological contexts exclude reordering the objects, while the
    # position of the initial time adverb can still alternate.
    timed = "Сначала он выбрал чай, кофе и какао."
    for option in flex.edits(timed, tmp_path):
        assert not option.kind.startswith("flex-group")
        assert apply(timed, [option]).endswith("чай, кофе и какао.")


def test_rank_reference_in_the_next_sentence(monkeypatch, tmp_path):
    _install(monkeypatch, _enumeration())
    base = "Она купила чай, кофе и какао."
    assert flex.edits(base, tmp_path)
    for next_sentence in (
        " Первое ей понравилось больше.",
        " Второй напиток оказался холодным.",
        "\nПоследний отдала соседу.",
    ):
        assert not flex.edits(base + next_sentence, tmp_path)


def test_crossing_a_transitive_verb_changes_the_focus(monkeypatch, tmp_path):
    tree = (
        _Node("Сервер", "сервер", "NOUN", "Case=Nom|Number=Sing", 2, "nsubj"),
        _Node("также", "также", "ADV", "_", 2, "advmod"),
        _Node("поддерживает", "поддерживать", "VERB", "VerbForm=Fin|Number=Sing", -1, "root"),
        _Node("режим", "режим", "NOUN", "Case=Acc|Number=Sing", 2, "obj"),
        _Node(".", ".", "PUNCT", "_", 2, "punct"),
    )
    _install(monkeypatch, tree)
    text = "Сервер также поддерживает режим."
    assert "Сервер поддерживает также режим." not in {
        apply(text, [e]) for e in flex.edits(text, tmp_path)
    }


def test_prepositional_form_cannot_become_illegal(monkeypatch, tmp_path):
    base = _enumeration()
    tree = (
        _Node("Она", "она", "PRON", "Case=Nom|Number=Sing|Gender=Fem", 1, "nsubj"),
        _Node("говорила", "говорить", "VERB", "Number=Sing|Gender=Fem|VerbForm=Fin", -1, "root"),
        _Node("о", "о", "ADP", "_", 3, "case"),
        _Node("чае", "чай", "NOUN", "Case=Loc|Number=Sing", 1, "obl"),
        _Node("и", "и", "CCONJ", "_", 5, "cc"),
        _Node("овсе", "овёс", "NOUN", "Case=Loc|Number=Sing", 3, "conj"),
        base[-1],
    )
    _install(monkeypatch, tree)
    assert not flex.edits("Она говорила о чае и овсе.", tmp_path)


def test_converb_name_order_is_not_free(monkeypatch, tmp_path):
    tree = (
        _Node("Они", "они", "PRON", "Case=Nom|Number=Plur", 1, "nsubj"),
        _Node("вернулись", "вернуться", "VERB", "VerbForm=Fin|Number=Plur", -1, "root"),
        _Node(",", ",", "PUNCT", "_", 3, "punct"),
        _Node("посетив", "посетить", "VERB", "VerbForm=Conv", 1, "advcl"),
        # The parser can assign the wrong case to an indeclinable place name.
        _Node("Осло", "Осло", "PROPN", "Case=Nom|Number=Sing", 3, "nsubj"),
        _Node("и", "и", "CCONJ", "_", 6, "cc"),
        _Node("Токио", "Токио", "PROPN", "Case=Nom|Number=Sing", 4, "conj"),
        _Node(".", ".", "PUNCT", "_", 1, "punct"),
    )
    _install(monkeypatch, tree)
    assert not any(
        e.kind.startswith("flex-group")
        for e in flex.edits("Они вернулись, посетив Осло и Токио.", tmp_path)
    )


def test_a_return_can_refer_to_another_actor(monkeypatch, tmp_path):
    tree = (
        _Node("Он", "он", "PRON", "Case=Nom|Number=Sing", 1, "nsubj"),
        _Node("уехал", "уехать", "VERB", "VerbForm=Fin|Number=Sing", -1, "root"),
        _Node(",", ",", "PUNCT", "_", 6, "punct"),
        _Node("после", "после", "ADP", "_", 4, "case"),
        _Node("возвращения", "возвращение", "NOUN", "Case=Gen|Number=Sing", 6, "obl"),
        _Node("она", "она", "PRON", "Case=Nom|Number=Sing|Gender=Fem", 6, "nsubj"),
        _Node("позвонила", "позвонить", "VERB", "VerbForm=Fin|Number=Sing|Gender=Fem", 1, "conj"),
        _Node(".", ".", "PUNCT", "_", 1, "punct"),
    )
    _install(monkeypatch, tree)
    text = "Он уехал, после возвращения она позвонила."
    assert not flex.edits(text, tmp_path)


def test_impersonal_modal_uses_complete_object(monkeypatch, tmp_path):
    # Leave an ambiguous sentence-initial nominal's capitalization intact.
    # A modal in initial position still permits raising its entire object.
    tree = (
        _Node("Можно", "можно", "ADV", "_", -1, "root"),
        _Node("менять", "менять", "VERB", "VerbForm=Inf", 0, "csubj"),
        _Node("цвет", "цвет", "NOUN", "Case=Acc|Number=Sing", 1, "obj"),
        _Node("фона", "фон", "NOUN", "Case=Gen|Number=Sing", 2, "nmod"),
        _Node(".", ".", "PUNCT", "_", 0, "punct"),
    )
    _install(monkeypatch, tree)
    text = "Можно менять цвет фона."
    assert {apply(text, [e]) for e in flex.edits(text, tmp_path)} == {"Цвет фона можно менять."}


def test_later_numeric_correspondence_blocks_permutation(monkeypatch, tmp_path):
    _install(monkeypatch, _enumeration())
    base = "Она купила чай, кофе и какао."
    for continuation in (
        " Цены составили соответственно 3, 5 и 7 рублей.",
        " Их масса в указанном порядке равна 20, 40 и 50 граммам.",
        " За первый напиток она заплатила 3 рубля, за второй 5 рублей.",
    ):
        assert not flex.edits(base + continuation, tmp_path)


def test_date_must_not_uncapitalize_a_possible_title(monkeypatch, tmp_path):
    tree = (
        _Node("Большой", "большой", "ADJ", "Case=Nom|Number=Sing", 1, "amod"),
        _Node("театр", "театр", "NOUN", "Case=Nom|Number=Sing|Gender=Masc", 2, "nsubj"),
        _Node("открылся", "открыться", "VERB", "VerbForm=Fin|Number=Sing|Gender=Masc", -1, "root"),
        _Node("в", "в", "ADP", "_", 5, "case"),
        _Node("2020", "2020", "NUM", "_", 5, "nummod"),
        _Node("году", "год", "NOUN", "Case=Loc|Number=Sing", 2, "obl"),
        _Node(".", ".", "PUNCT", "_", 2, "punct"),
    )
    _install(monkeypatch, tree)
    text = "Большой театр открылся в 2020 году."
    assert not flex.edits(text, tmp_path)
