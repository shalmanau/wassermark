"""Regression examples for the writer-side Russian grammar proposals."""

import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from wassermark import meaning_forms as forms
from wassermark.meaning_text import words


def node(word, pos, rel, head, feats="", lemma=None):
    return SimpleNamespace(
        word=word,
        lemma=lemma or word.lower(),
        pos=pos,
        rel=rel,
        head=head,
        feats=feats,
        named=pos == "PROPN",
    )


def rules(rule, tree):
    return list(rule(tree, tuple(n.word.lower() for n in tree)))


def test_empty_or_other_language_never_loads_models(tmp_path):
    assert forms.edits("", tmp_path) == []
    assert forms.edits("Only a short text.", tmp_path) == []


@pytest.mark.parametrize(
    ("noun", "gender", "animacy", "expected"),
    (
        ("тетради", "Fem", "Inan", ["две"]),
        ("окна", "Neut", "Inan", ["два"]),
        ("карандаша", "Masc", "Inan", ["два"]),
        ("брата", "Masc", "Anim", []),
        ("мая", "Masc", "Inan", []),
    ),
)
def test_small_cardinal_respects_agreement(noun, gender, animacy, expected):
    tree = (
        node("Купили", "VERB", "root", -1),
        node("2", "NUM", "nummod:gov", 2),
        node(
            noun,
            "NOUN",
            "obj",
            0,
            f"Number=Sing|Case=Gen|Gender={gender}|Animacy={animacy}",
            "май" if noun == "мая" else None,
        ),
    )
    assert [r.output for r in rules(forms._counts, tree)] == expected


def test_small_numbers_avoid_ranges_and_mixed_numeric_series():
    count = node("3", "NUM", "nummod:gov", 1)
    group = node("дома", "NOUN", "nsubj", 2, "Number=Sing|Case=Gen|Gender=Masc")
    tree = (count, group, node("продали", "VERB", "root", -1))
    assert [r.output for r in rules(forms._counts, tree)] == ["три"]
    assert not rules(forms._counts, tree + (node("4", "NUM", "nummod", 1),))
    assert not rules(
        forms._counts,
        (
            node("2", "NUM", "nummod", 2),
            node("–", "PUNCT", "punct", 2),
            node("3", "NUM", "nummod:gov", 3),
            group,
        ),
    )


def test_abbreviated_units_do_not_get_spelled_out_counts():
    tree = (
        node("Пришло", "VERB", "root", -1),
        node("6", "NUM", "nummod:gov", 2),
        node("тыс", "NOUN", "nsubj", 0, "Case=Gen|Number=Plur"),
        node(".", "PUNCT", "punct", 2),
        node("гостей", "NOUN", "nmod", 2, "Case=Gen|Number=Plur"),
    )
    assert not rules(forms._counts, tree)


def test_adverb_may_control_a_preposition_outside_its_own_span():
    # Even a correct lexical alternation cannot preserve «во» before «снова».
    head = node("созданный", "VERB", "acl", 3, "VerbForm=Part|Voice=Pass")
    tree = (
        node("во", "ADP", "case", 3),
        node("вновь", "ADV", "advmod", 2),
        head,
        node("союз", "NOUN", "obl", -1),
    )
    assert not rules(forms._qualifiers, tree)
    finite = (
        node("Там", "ADV", "advmod", 2),
        node("вновь", "ADV", "advmod", 2),
        node("работали", "VERB", "root", -1, "VerbForm=Fin"),
    )
    assert [r.output for r in rules(forms._qualifiers, finite)] == ["снова"]


def test_nominal_chain_does_not_hide_competing_plural_antecedent():
    tree = (
        node("Дома", "NOUN", "nsubj", -1, "Case=Nom|Number=Plur"),
        node("на", "ADP", "case", 2),
        node("территории", "NOUN", "nmod", 0, "Case=Loc|Number=Sing"),
        node("посёлков", "NOUN", "nmod", 2, "Case=Gen|Number=Plur"),
    )
    assert forms._other_antecedent(tree, 3)
    assert not forms._other_antecedent(tree, 2)


def test_goal_excludes_correlative_and_negated_clauses():
    marker = node("чтобы", "SCONJ", "mark", 5)
    tail = (
        node("закончить", "VERB", "advcl", 0, "VerbForm=Inf"),
        node("работу", "NOUN", "obj", 5),
    )
    for blocked in ("то", "того", "не"):
        tree = (
            node("Решили", "VERB", "root", -1),
            node("на", "ADP", "case", 2),
            node(blocked, "PRON", "obl", 0),
            node(",", "PUNCT", "punct", 5),
            marker,
            *tail,
        )
        assert not any(r.kind == "goal" for r in rules(forms._simple, tree))


def test_preposition_repeat_has_a_phonological_guard():
    assert forms._repeat("об", "астрономии") == "об"
    assert forms._repeat("об", "работе") == "о"
    assert forms._repeat("в", "второй") is None
    assert forms._repeat("с", "старшим") is None
    assert forms._repeat("между", "домами") is None


_FIN = "Tense=Past|VerbForm=Fin|Number=Sing|Gender=Masc|Mood=Ind"
_SUB = "Case=Nom|Number=Sing|Gender=Masc|Animacy=Anim"


def subject(name="Иван", rival=False):
    first = (
        node(name, "PROPN", "nsubj", 1, _SUB),
        node("читал", "VERB", "root", -1, _FIN),
    )
    if rival:
        first += (
            node("Сергею", "PROPN", "iobj", 1, _SUB.replace("Case=Nom", "Case=Dat")),
        )
    return first + (
        node("книгу", "NOUN", "obj", 1, "Case=Acc|Gender=Fem|Number=Sing"),
        node(".", "PUNCT", "punct", 1),
    )


def test_name_must_already_be_present_and_unambiguous():
    proposals = list(forms._personal(subject(), subject()))
    assert [x.output for x in proposals] == ["он"]
    assert not list(forms._personal(subject(), subject("Сергей")))
    assert not list(forms._personal(subject(), subject(rival=True)))
    assert not list(forms._personal(subject(), ()))


def test_implicit_subject_has_explicit_anchor_and_agreement():
    gap = (
        node("Писал", "VERB", "root", -1, _FIN),
        node("роман", "NOUN", "obj", 0, "Case=Acc|Gender=Masc|Number=Sing"),
        node(".", "PUNCT", "punct", 0),
    )
    assert [r.output for r in forms._personal(gap, subject())] == ["он писал"]
    assert not list(forms._personal(gap, ()))
    assert not list(forms._personal(gap, subject(rival=True)))
    feminine = (
        node("Писала", "VERB", "root", -1, _FIN.replace("Masc", "Fem")),
        *gap[1:],
    )
    assert not list(forms._personal(feminine, subject()))
    postposed = (gap[0], node("Сергей", "PROPN", "nsubj", 0, _SUB), gap[2])
    assert not list(forms._personal(postposed, subject()))


def test_writer_preserves_quoted_text_and_filters_duplicate_surfaces(
    tmp_path, monkeypatch
):
    """The writer applies a candidate only to ordinary unquoted word spans."""

    def fake_tree(tokens):
        return tuple(node(s, "NOUN", "dep", -1) for s in tokens)

    def fake_rules(tree):
        for i, n in enumerate(tree):
            if n.word.lower() == "позже":
                yield forms._Rule(i, i + 1, "позднее", "comparison", 0.9)
                yield forms._Rule(i, i + 1, "позднее", "comparison", 1.1)
                yield forms._Rule(i, i + 1, "ПОЗЖЕ", "comparison", 0.5)

    monkeypatch.setattr(forms, "_load", lambda *_: SimpleNamespace(parse=fake_tree))
    monkeypatch.setattr(forms, "_forms", fake_rules)
    s = "«Позже наступил вечер», — ответил он.\n\nПозже мы ушли домой."
    edits = forms.edits(s, tmp_path)
    assert len(edits) == 1
    e = edits[0]
    assert (e.start, e.end, e.cost, e.text) == (
        s.rindex("Позже"),
        len(s) - len(" мы ушли домой."),
        0.9,
        "Позднее",
    )
    assert s[e.start : e.end] == "Позже"
    assert forms.edits(s, tmp_path) == edits


@pytest.fixture
def runtime():
    value = os.getenv("WASSERMARK_RUNTIME")
    if not value:
        pytest.skip(
            "Set WASSERMARK_RUNTIME to the prepared S87 folder for parser tests"
        )
    return Path(value)


def test_real_parser_offsets_and_calendar(runtime):
    text = "В 1996 году учёные открыли лабораторию. «В 1997 году я уехал», — сказал он."
    result = forms.edits(text, runtime)
    assert any(
        text[e.start : e.end] == "1996 году" and e.text == "1996-м" for e in result
    )
    assert all(0 <= e.start < e.end <= text.index("«") for e in result)
    assert all(words(e.text) != words(text[e.start : e.end]) for e in result)


def test_real_parser_avoids_expanding_contrast_and_goals_in_counterexamples(runtime):
    s = "Он не только пел, но и танцевал. Она согласилась на то, чтобы лечь пораньше."
    result = forms.edits(s, runtime)
    assert not {e.kind for e in result}.intersection({"forms-goal", "forms-contrast"})


@pytest.mark.parametrize(
    ("text", "forbidden"),
    [
        ("Хоккеист занял место в основном составе.", "главным образом"),
        ("Он появился в основном здании школы.", "главным образом"),
        ("В течение года он поставил деревянную церковь.", "на протяжении"),
        ("В течение года он построил школу.", "на протяжении"),
        ("Этот лагерь оказался самым большим в стране.", "наиболее"),
        ("Это простое, но полноценное решение.", "однако"),
        ("Он предложил простое, но полноценное лечение.", "однако"),
        (
            "Впоследствии погибший в бою офицер передал письмо командиру.",
            "в дальнейшем",
        ),
        ("Впоследствии он погиб в бою.", "в дальнейшем"),
        ("Кроме того, это самый первый день лета.", "помимо этого"),
        ("Мы проиграли, кроме того, что потеряли два мяча.", "помимо этого"),
        ("Посёлок вошёл во вновь образованный округ.", "снова"),
        ("Он согнул лист вдвое и убрал в ящик.", "в два раза"),
        ("Ранее в городе действовали два трамвайных маршрута.", "до этого"),
        ("Памятник впервые был упомянут в печати.", "в первый раз"),
        ("Команда впервые в истории одержала победу.", "в первый раз"),
        ("В наши времена и сейчас люди обсуждают важные темы.", "в настоящее время"),
        (
            "Директор по исследованиям, разработкам и закупкам начал переговоры.",
            "а также",
        ),
        ("Мы обсуждали расходы на хранение и обслуживание оборудования.", "и на"),
        ("Мы взяли коробки, которые упаковали вчера.", "упаковавшие"),
        (
            "В центре стояли дома на территории районов, располагавшихся на берегу озера.",
            "которые",
        ),
        ("Они используют мешки для хранения зерна.", "с целью"),
        ("В 1950 — 1951 годах посёлок был реконструирован.", "по 1951 год"),
        ("В течение года стебель рос до трёх метров.", "на протяжении"),
    ],
)
def test_real_parser_avoids_ambiguous_contexts(runtime, text, forbidden):
    assert not any(forbidden in e.text.lower() for e in forms.edits(text, runtime))


@pytest.mark.parametrize(
    ("text", "kind", "before", "after"),
    [
        (
            "В настоящее время город обслуживают новые автобусы.",
            "now",
            "В настоящее время",
            "Сейчас",
        ),
        (
            "В городе проживало более 12 тысяч человек.",
            "count",
            "более 12",
            "более двенадцати",
        ),
        ("Вернувшись домой, мы вновь посетили музей.", "again", "вновь", "снова"),
        ("Новый образец вдвое тяжелее предыдущего.", "factor", "вдвое", "в два раза"),
        (
            "В 1950 — 1951 годах посёлок входил в состав соседнего округа.",
            "period",
            "В 1950 — 1951 годах",
            "С 1950 по 1951 год",
        ),
    ],
)
def test_real_parser_keeps_compatible_alternatives(runtime, text, kind, before, after):
    edits = forms.edits(text, runtime)
    assert any(
        e.kind == "forms-" + kind
        and text[e.start : e.end] == before
        and e.text == after
        for e in edits
    )


@pytest.mark.parametrize(
    ("text", "kind"),
    [
        ("И по расположению и по устройству павильоны были похожи.", "contract"),
        ("Город был основан по указу от 1754 года.", "elliptic"),
        ("Клуб посетили более 6 тыс. зрителей.", "count"),
        ("Принятый в 1989 году проект был отложен на десять лет.", "elliptic"),
        ("Совещание назначено на 1 июня 2023 года.", "copula"),
        ("Постановление позволяет гражданам выбирать язык обучения.", "analytical"),
        ("Герой возвращается из будущего в настоящее время.", "now"),
        ("Сейчас или никогда читатель решает судьбу героя.", "now"),
        ("После этого дома находился сквер.", "sequence"),
        ("После этого завтрака всем стало плохо.", "sequence"),
        ("Затем и приехал, чтобы увидеть его.", "sequence"),
        ("Затем и приехал, чтобы увидеть его.", "goal"),
        ("Группа пришла затем, чтобы получить документы.", "goal"),
        ("Она сказала, чтобы идти домой.", "goal"),
        ("Ранее 2020 года данным видом здесь никто не интересовался.", "earlier"),
        ("На два дня ранее поезд ушёл в депо.", "earlier"),
        ("За несколько дней ранее музей открыл двери для публики.", "earlier"),
        ("В течение года семье предстояло выплатить долг.", "duration"),
        ("В течение минуты он успевал сделать пять шагов.", "duration"),
        ("На занятия дважды два человека не приходили.", "frequency"),
        ("Впервые за пять лет у нас появились свободные места.", "first"),
        (
            "Фермеры купили тракторы, которые перевезли в ангары, построенные на востоке участка.",
            "relative",
        ),
    ],
)
def test_real_parser_blocks_doubtful_frames(runtime, text, kind):
    assert all(e.kind != "forms-" + kind for e in forms.edits(text, runtime))


def test_pronoun_does_not_inherit_name_capitalization(tmp_path, monkeypatch):
    s = "Вчера Иван читал книгу."
    t = (
        node("Вчера", "ADV", "advmod", 2),
        node("Иван", "PROPN", "nsubj", 2, _SUB),
        node("читал", "VERB", "root", -1, _FIN),
        node("книгу", "NOUN", "obj", 2, "Case=Acc|Gender=Fem|Number=Sing"),
        node(".", "PUNCT", "punct", 2),
    )
    monkeypatch.setattr(
        forms, "_load", lambda *_: SimpleNamespace(parse=lambda tokens: t)
    )
    monkeypatch.setattr(
        forms, "_forms", lambda _: [forms._Rule(1, 2, "он", "pronoun", 1.3)]
    )
    assert [e.text for e in forms.edits(s, tmp_path)] == ["он"]
