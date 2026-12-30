"""S99 positive and adversarial contexts. No article names are needed by the editor."""
from importlib.util import find_spec

import pytest

from wassermark.meaning_mentions import mention_edits
from wassermark.meaning_text import Edit, SEED, _Profile, _pieces, apply


RU = pytest.mark.skipif(find_spec("pymorphy3") is None, reason="optional Russian morphology")
# Leave enough intervening narrative for a natural full restatement.
GAP = ("Погода в тот день была ясной и тёплой. Рано утром экспедиция отправилась к пристани, "
       "на которой остались свёрнутые палатки. " * 7).strip() + "\n\n"
EN_GAP = ("The road to the shore had taken us past the harbour and the old lighthouse "
          "before we reached the causeway. " * 6).strip() + "\n\n"
PERSON = "Сергей Павлович Петров был автором проекта. "
EN_PERSON = "Robin Jones (born 1965) is a composer. "
ORG = "Российская академия наук (РАН) избрала нового президента. "
EN_ORG = "The World Health Organization (WHO) issued a report. "


def changes(text):
    edits = mention_edits(text)
    assert edits == mention_edits(text)
    for e in edits:
        assert isinstance(e, Edit) and 0 <= e.start < e.end <= len(text)
        assert e.kind.startswith("mention_") and e.cost > 0
        assert e.text and all(w.isalpha() for w in e.text.split(" "))
        assert text[e.start:e.end] != e.text
        for protected in (False, True):
            profile = _Profile(_pieces(text), protected, SEED)
            other = _Profile(_pieces(apply(text, [e])), protected, SEED)
            assert profile.value() ^ profile.delta(e)[2] == other.value()
    return [(text[e.start:e.end], e.text) for e in edits]


@RU
@pytest.mark.parametrize("body,old,new", [
    ("Петров получил награду.", "Петров", "Сергей Петров"),
    ("Для Петрова это значило многое.", "Петрова", "Сергея Петрова"),
    ("К Петрову приехал друг.", "Петрову", "Сергею Петрову"),
    ("Редактор пригласил Петрова в студию.", "Петрова", "Сергея Петрова"),
    ("С Петровым работал молодой художник.", "Петровым", "Сергеем Петровым"),
    ("О Петрове сняли документальный фильм.", "Петрове", "Сергее Петрове"),
])
def test_male_cases(body, old, new):
    assert changes(PERSON + GAP + body) == [(old, new)]


@RU
@pytest.mark.parametrize("body,old,new", [
    ("Петрова предложила свой план.", "Петрова", "Анна Петрова"),
    ("От Петровой ждали ответа.", "Петровой", "Анны Петровой"),
    ("К Петровой подошли дети.", "Петровой", "Анне Петровой"),
    ("Все поздравили Петрову.", "Петрову", "Анну Петрову"),
    ("С Петровой работали соседи.", "Петровой", "Анной Петровой"),
    ("О Петровой вспоминали часто.", "Петровой", "Анне Петровой"),
])
def test_female_cases(body, old, new):
    text = "А́нна Ива́новна Петро́ва опубликовала статью. " + GAP + body
    assert changes(text) == [(old, new)]


@RU
def test_oblique_first_mention_and_full_form_preservation():
    text = "Я беседовал с Сергеем Павловичем Петровым. " + GAP
    assert changes(text + "Петров подготовил отчёт.") == [("Петров", "Сергей Петров")]
    tail = "Эту работу посвятили Сергею Павловичу Петрову."
    assert changes(text + tail) == [
        ("Сергею Павловичу Петрову", "Сергею Петрову"),
        ("Сергею Павловичу Петрову", "Петрову"),
    ]
    assert changes("Сергей Петров написал книгу. " + GAP + tail) == []


@RU
@pytest.mark.parametrize("other", [
    "Игорь Петров прислал заметку.",
    "Участником стал и Сергей Иванович Петров.",
    "Директором стала Анна Петрова.",
    "Петров Игорь Иванович подписал приказ.",
    "С. И. Петров был вторым кандидатом.",
    "И. Петров тоже принял участие.",
    "В книге было написано «Игорь Петров».",
])
def test_russian_competing_people_even_after_the_target(other):
    assert not changes(PERSON + GAP + "Петров работал над книгой. " + other)


@RU
@pytest.mark.parametrize("part", [
    "В городе Петров состоялось собрание.",
    "Новая улица Петрова проходит у парка.",
    "Именем Петрова назвали музей.",
    "Участвовал С. П. Петров.",
    "Никто не знал, что он предложит.",
    "Петров-Соколов подготовил отчёт.",
    "Секретарь спросил: «Петров подготовил отчёт?»",
    "Он написал: «В газете „Сергей Петров“ была ошибка».",
    "«Петров подготовил отчёт.",
    "— Петров подготовил отчёт.",
    "(Петров подготовил отчёт.)",
    "Примечания\nПетров подготовил отчёт.",
    "В журнале опубликован текст: — Петров подготовил отчёт.",
])
def test_russian_unsafe_context(part):
    assert not changes(PERSON + GAP + part)


@RU
def test_lexical_homonyms_and_unknown_surname():
    assert not changes("Иван Мороз приехал вчера. " + GAP + "Мороз ударил ночью.")
    assert not changes("Александр Пушкин посетил лицей. " + GAP + "Пушкин стал городом.")
    assert not changes("Павел Александрович Жуктрям ехал домой. " + GAP + "Александрович выступил.")
    assert not changes("Петров впервые выступил на сцене. " + GAP + "Петров выбрал пьесу.")


@pytest.mark.parametrize("intro", [
    "Robin Jones (born in 1980) is an actor. ",
    "Robin Jones (May 5, 1940 – September 15, 2019) was a writer. She grew up in Bristol. ",
    "Robin Jones was born in a village near the city. ",
])
def test_english_anchor(intro):
    assert changes(intro + EN_GAP + "Jones played the piano.") == [("Jones", "Robin Jones")]
    assert changes(intro + EN_GAP + "Robin Jones played the piano.") == [("Robin Jones", "Jones")]


def test_three_part_name_is_not_split_into_arbitrary_components():
    text = "Robin David Jones (born 1986) is a musician. " + EN_GAP
    text += "Jones composed the piece. " + EN_GAP + "Jones recorded it."
    assert changes(text) == [("Jones", "Robin David Jones")]


@pytest.mark.parametrize("part", [
    "Jones attended school. Alice Jones enrolled later.",
    "Jones attended school. A. Jones worked in another city.",
    "Jones Street was closed for the day.",
    "A. Robin Jones signed a new contract.",
    "Jones's daughter joined the club.",
    "Mrs. Jones became a patron.",
    "Dr. Jones supported the work.",
    '"Jones joined the orchestra," the critic wrote.',
    "She said, ‘Jones joined the orchestra.’",
    "References\nJones joined the orchestra.",
])
def test_english_unsafe_context(part):
    assert not changes(EN_PERSON + EN_GAP + part)


def test_no_name_derived_from_a_title_or_an_unintroduced_surname():
    assert not changes("Green Park was the main subject. " + EN_GAP + "Park was on the map.")
    assert not changes("They quoted ‘Robin Jones (born 1965)’. " + EN_GAP + "Jones was a composer.")
    assert not changes("Jones left the station. " + EN_GAP + "Jones went home.")
    assert not changes("Northern Union (1888–1900) was a party. " + EN_GAP + "Union was divided.")
    assert not changes("Robin Brown (born 1970) wore brown. " + EN_GAP + "Brown was everywhere.")


def test_full_reference_immediately_after_surname():
    text = EN_PERSON + EN_GAP + "Jones studied theory. Robin Jones published an essay."
    assert changes(text) == [("Robin Jones", "Jones")]


@RU
def test_acronym_subject_agreement_and_earliest_mention():
    phrase = "Российская академия наук"
    assert changes(ORG + GAP + "РАН опубликовала статью.") == [("РАН", phrase)]
    reverse = "РАН (Российская академия наук) выпустила отчёт. "
    assert changes(reverse + GAP + "РАН опубликовала статью.") == [("РАН", phrase)]
    assert changes(ORG + "РАН выпустила отчёт. " + phrase + " предложила план.") == [(phrase, "РАН")]
    assert not changes(ORG + GAP + "РАН опубликовал статью.")
    assert not changes(ORG + GAP + "Недавно в РАН работала моя знакомая.")
    assert not changes("РАН выпустила отчёт. " + GAP + "РАН опубликовала статью.")
    assert not changes(ORG + GAP + "Районная администрация науки (РАН) объявила конкурс. РАН начала работу.")


def test_english_acronym_needs_explicit_unique_definition():
    full = "World Health Organization"
    assert changes(EN_ORG + EN_GAP + "WHO published a study.") == [("WHO", "The " + full)]
    assert changes(EN_ORG + EN_GAP + "The WHO published a study.") == [("WHO", full)]
    assert changes(EN_ORG + "The WHO issued an update. The " + full + " met weekly.") == []
    assert changes(EN_ORG + "The WHO issued an update. The " + full + " published the results.") == [(full, "WHO")]
    assert not changes("WHO met last week. " + EN_GAP + "WHO published a study.")
    assert not changes("Robin David Jones (RDJ) is a writer. " + EN_GAP + "RDJ published a study.")
    assert not changes(EN_ORG + "The World Housing Office (WHO) met. " + EN_GAP + "WHO issued a study.")
    assert not changes("“The World Health Organization (WHO) issued a report.” " + EN_GAP + "WHO published results.")


def test_empty_and_short_input():
    for text in ("", " ", "—", "Я", "Hello", "Петров Иван", "Jones", EN_PERSON + "Jones joined a band."):
        assert not mention_edits(text)
