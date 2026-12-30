"""Subject recovery depends on discourse, not just gender agreement."""
from dataclasses import replace
from itertools import combinations
import os

import pytest

from wassermark import meaning_subject as subject
from wassermark.meaning_syntax import _Node
from wassermark.meaning_text import SEED, _Profile, _pieces, apply, words

MODELS = os.environ.get("WASSERMARK_UDPIPE")
requires_models = pytest.mark.skipif(not MODELS, reason="optional local UDPipe 2.5 SynTagRus")
PAST = "Gender=Masc|Mood=Ind|Number=Sing|Tense=Past|VerbForm=Fin|Voice=Act"


def _sample():
    return (
        _Node("Он", "он", "PRON", "Case=Nom|Gender=Masc|Number=Sing|Person=3", 1, "nsubj"),
        _Node("работал", "работать", "VERB", PAST, -1, "root"),
        _Node("дома", "дома", "ADV", "_", 1, "advmod"),
        _Node(".", ".", "PUNCT", "_", 1, "punct"),
    )


def _short():
    _, verb, adv, dot = _sample()
    return replace(verb, word="Работал"), replace(adv, head=0), replace(dot, head=0)


class _Parser:
    def __init__(self, trees):
        self._data = {tuple(t.word for t in tree): tree for tree in trees}

    def parse(self, tokens):
        return self._data.get(tokens, ())


def test_non_russian_text_never_loads_grammar(tmp_path):
    for text in ("", "John left. Slept.", "2024"):
        assert subject.subject_edits(text, model_dir=tmp_path) == ()


def test_dependency_check_preserves_other_roles_and_agreement():
    trees = _sample(), _short()
    parser = _Parser(trees)
    doc = subject._Document("Он работал дома.")
    clause = subject._clause(parser, doc, bytearray(len(doc.text)), 0, doc.text)
    edits = list(subject._variants(clause, parser, subject._Actor("он"), False, False, set()))
    assert [apply(doc.text, (e,)) for e in edits] == ["Работал дома."]
    verb, adv, dot = _short()
    for changed in (
        (replace(verb, lemma="изменить"), adv, dot),
        (replace(verb, feats=PAST.replace("Masc", "Fem")), adv, dot),
        (replace(verb, feats=PAST.replace("Past", "Pres")), adv, dot),
        (replace(verb, feats=PAST.replace("Act", "Pass")), adv, dot),
        (verb, replace(adv, rel="obj"), dot),
        (verb, replace(adv, head=2), dot),
    ):
        other = _Parser((_sample(), changed))
        assert not list(subject._variants(clause, other, subject._Actor("он"), False, False, set()))


def test_pronoun_insertion_is_reparsed_and_preserves_offsets():
    text = "Работал дома."
    parser = _Parser((_sample(), _short()))
    doc = subject._Document("  " + text)
    clause = subject._clause(parser, doc, bytearray(len(doc.text)), 2, text)
    no_more = lambda starts: list(subject._variants(
        clause, parser, subject._Actor("он"), False, False, starts))
    assert no_more({"он"}) == []
    edits = no_more(set())
    assert len(edits) == 1
    assert (edits[0].start, edits[0].end) == (2, 9)
    assert apply(doc.text, edits) == "  Он работал дома."


@pytest.mark.parametrize("features,pronoun", [
    ("Number=Sing|Gender=Masc", "он"), ("Number=Sing|Gender=Fem", "она"),
    ("Number=Sing|Gender=Neut", ""), ("Number=Plur", "они"), ("Gender=Masc", ""),
])
def test_number_and_gender(features, pronoun):
    assert subject._shape(replace(_sample()[1], feats=features)) == pronoun


def test_passive_uses_the_auxiliary():
    _, verb, _, _ = _sample()
    aux = replace(verb, word="Был", pos="AUX", head=1, rel="aux:pass")
    participle = replace(verb, word="вызван", feats="Gender=Masc|VerbForm=Part|Voice=Pass")
    assert subject._predicate((aux, participle)) == (1, 0, "он")
    assert subject._predicate((participle,)) == (0, -1, "")


def _edits(text, raw=False):
    pytest.importorskip("ufal.udpipe")
    pytest.importorskip("pymorphy3")
    if raw:
        return subject._subject_edits(text, MODELS, "raw")
    return subject.subject_edits(text, model_dir=MODELS)


@requires_models
@pytest.mark.parametrize(("intro", "next_sentence", "reading"), [
    ("Сергей Петров окончил школу.", "Учился в университете.", "Он учился в университете."),
    ("Сергей Петров окончил школу.", "Учился в университете.", "Петров учился в университете."),
    ("Анна Петрова окончила школу.", "Поступила в университет.", "Она поступила в университет."),
    ("Анна Петрова окончила школу.", "Поступила в университет.", "Петрова поступила в университет."),
    ("Студенты приехали в город.", "Они работали в библиотеке.", "Работали в библиотеке."),
    ("Сергей Петров окончил школу.", "Он поступил в университет.", "Поступил в университет."),
    ("Сергей Петров окончил школу.", "Не поступил в университет.", "Он не поступил в университет."),
    ("Сергей Петров работал в мастерской.", "В 1942 году был призван в армию.",
     "В 1942 году он был призван в армию."),
    ("Сергей Петров начал службу.", "Лейтенант Сергей Петров командовал взводом.",
     "Лейтенант Петров командовал взводом."),
])
def test_local_subject_variants(intro, next_sentence, reading):
    text = intro + " " + next_sentence
    edits = _edits(text, raw=True)
    assert intro + " " + reading in {apply(text, [e]) for e in edits}
    assert edits == _edits(text, raw=True)
    for left, right in combinations(edits, 2):
        assert left.start < right.end and right.start < left.end
    for e in edits:
        assert len(intro) < e.start < e.end <= len(text)
        assert e.cost > 0 and words(text[e.start:e.end]) != words(e.text)
        for safe in (True, False):
            p = _Profile(_pieces(text), safe, SEED)
            marked = _Profile(_pieces(apply(text, [e])), safe, SEED)
            assert p.value() ^ marked.value() == p.delta(e)[2]


@requires_models
@pytest.mark.parametrize("text", [
    "Пришёл. Увидел. Он позвонил в офис.",
    "Я окончил университет. Работал в библиотеке. В 1978 году Иван Петров начал работу.",
    "Сергей Петров позвонил Ивану Иванову. Работал в университете.",
    "Иван встретил Петра. Пришёл в университет.",
    "Анна Петрова помогла Ирине. Позже она начала исследование.",
    "Сергей Петров окончил школу. Он вернулся домой. Игорь Петров поступил в университет.",
    "Вместе с Иваном Ивановым Сергей Петров приехал домой. Работал в университете.",
    "Сергей Петров окончил школу. Она работала в университете.",
    "Сергей Петров окончил школу. Поступила в университет.",
    "Сергей Петров окончил школу. Мария Иванова переехала в Москву.",
    "Сергей Петров командовал взводом. Взвод Петрова прибыл в село. Получил награду.",
    "Сергей Петров узнал, что Иван Иванов окончил школу. Работал в университете.",
    "Студенты прибыли в Москву. Их наградили за успехи.",
    "Студенты приехали в Москву. Наградили лучших. Стали учиться в школе.",
    "Сергей Петров вернулся из армии. Его направили в училище.",
    "Сергей Петров окончил школу. Позднее приехал Иван Иванов.",
    "Сергей Петров начал работу. «Он закончил школу», — сказала мать. Приехал в Москву.",
    "Сергей Петров начал работу. Он сказал: «Поступил в университет». Начал исследование.",
    "Сергей Петров окончил школу. Только он поступил в университет.",
    "Сергей Петров окончил школу. Он сам подготовил заявление.",
    "Сергей Петров окончил школу. Он же поступил в университет.",
    "Сергей Петров окончил школу.\n— Он поступил в университет.",
    "Поезд прибыл на станцию. Остановился у платформы.",
    "Сергей Петров окончил школу. Его брат начал работать. Поступил в университет.",
    "Сергей Петров работал в библиотеке. Его пригласил Иван Иванов. С 1999 года работал в школе.",
])
def test_refuse_uncertain_actors_and_focused_subjects(text):
    assert not _edits(text, raw=True)


@requires_models
def test_passive_agent_breaks_the_chain():
    text = "Сергей Петров окончил школу. Был замечен полицейским. В следующем году работал в университете."
    assert all(e.start < text.index("В следующем") for e in _edits(text))


@requires_models
def test_switch_to_new_subject_never_uses_an_earlier_surname():
    text = "Сергей Петров окончил школу. Иван Иванов начал работать. Поступил в университет."
    edits = _edits(text)
    assert edits and all("Петров" not in e.text for e in edits)


@requires_models
def test_no_three_identical_subject_starts_in_succession():
    text = ("Сергей Петров родился в селе. Работал в городе. Изучал живопись. "
            "Участвовал в выставках. Преподавал в лицее.")
    edits = _edits(text)
    for start in ("Он", "Петров"):
        marked = apply(text, [e for e in edits if e.text.startswith(start + " ")])
        initial = [words(s)[0] for _, s in subject.sentences(marked)]
        assert not any(a == b == c == start.lower() for a, b, c in zip(initial, initial[1:], initial[2:]))


@requires_models
def test_immediate_repetition_and_marked_emphasis_lose_priority():
    text = "Сергей Петров окончил школу. Учился в университете. В 1991 году он опубликовал книгу."
    raw = _edits(text, raw=True)
    edits = _edits(text)
    ranked = subject._subject_edits(text, MODELS, "cost")
    assert set(edits) < set(raw)
    assert {e.text for e in ranked} == {e.text for e in raw}
    assert "Петров учился" not in {e.text for e in edits}
    assert "Он учился" in {e.text for e in edits}
    assert "Он в 1991 году опубликовал" not in {e.text for e in edits}
    assert "Петров опубликовал" in {e.text for e in edits}
    for a, b in zip(raw, ranked, strict=True):
        assert (b.cost == a.cost) if a in edits else (b.cost > a.cost)


@requires_models
def test_prefer_pronoun_in_a_story_without_ellipsis():
    text = "Сергей Петров окончил школу. Он поступил в университет."
    assert _edits(text, raw=True)
    assert not _edits(text)


@requires_models
def test_intransitive_plural_and_unambiguous_name():
    text = "Студенты приехали в город. Они работали в библиотеке. Затем вернулись в школу."
    assert any(e.text == "они вернулись" for e in _edits(text))
