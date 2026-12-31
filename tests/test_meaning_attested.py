"""S175 evidence checks and optional integration with the existing S171 assets."""

from dataclasses import replace
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from wassermark import meaning_attested as source
from wassermark.meaning_syntax import _Node, parse_session
from wassermark.meaning_text import apply, words


def alternatives(tree, generate, counts):
    bank = SimpleNamespace(bi=lambda a, b: counts.get((a, b), 0))
    fan, _ = source._topology(tree)
    forms = tuple(source.sub._norm(v.word) for v in tree)
    return {r.output for r in generate(tree, forms, fan, bank)}


def test_missing_assets_are_not_downloaded(tmp_path):
    for text in ("", "English only.", "Он был вынужден покинуть город."):
        assert not source.edits(text, tmp_path)


def test_modal_reordering_requires_a_dependent_infinitive_and_frequency():
    t = (
        _Node("Он", "он", "PRON", "Case=Nom", 1, "nsubj"),
        _Node("вынужден", "вынудить", "VERB", "Variant=Short", -1, "root"),
        _Node("был", "быть", "AUX", "Tense=Past", 1, "aux:pass"),
        _Node("уйти", "уйти", "VERB", "VerbForm=Inf", 1, "xcomp"),
    )
    pair = ("был", "вынужден")
    for count in (0, 1, 2):
        assert not alternatives(t, source._verbal, {pair: count})
    assert alternatives(t, source._verbal, {pair: 3}) == {"был вынужден"}
    for last in (replace(t[-1], feats="VerbForm=Fin"), replace(t[-1], head=2)):
        assert not alternatives(t[:-1] + (last,), source._verbal, {pair: 50})
    for first in (
        replace(t[0], word="Не", pos="PART"),
        replace(t[0], word="Лишь", pos="PART"),
    ):
        assert not alternatives((first,) + t[1:], source._verbal, {pair: 50})


def test_period_needs_attested_genitive_of_a_prolonged_event():
    t = (
        _Node("Во", "в", "ADP", "", 1, "case"),
        _Node("время", "время", "NOUN", "Case=Acc", 3, "obl"),
        _Node("войны", "война", "NOUN", "Case=Gen", 1, "nmod"),
        _Node("остановились", "остановиться", "VERB", "Tense=Past", -1, "root"),
    )
    assert alternatives(t, source._during, {("период", "войны"): 2}) == {"в период"}
    assert not alternatives(t, source._during, {("период", "войны"): 1})
    for event in (
        replace(t[2], feats="Case=Nom"),
        replace(t[2], word="взрыва", lemma="взрыв"),
        replace(t[2], head=3),
    ):
        assert not alternatives(
            t[:2] + (event, t[3]), source._during, {("период", event.word): 500}
        )


@pytest.fixture(scope="module")
def runtime():
    path = os.getenv("WASSERMARK_RUNTIME")
    if not path or not (Path(path) / source.sub.FILE).is_file():
        pytest.skip("Set WASSERMARK_RUNTIME to a prepared S171 folder")
    return Path(path)


@pytest.mark.parametrize(
    ("original", "expected"),
    [
        ("Он вынужден был покинуть город.", "Он был вынужден покинуть город."),
        (
            "Компания прекратила своё существование в декабре.",
            "Компания прекратила существование в декабре.",
        ),
        ("Здесь находилась большая усадьба.", "Здесь располагалась большая усадьба."),
        ("Во время войны город опустел.", "В период войны город опустел."),
        ("В ходе атаки отряд понёс потери.", "Во время атаки отряд понёс потери."),
        ("Он стал работать на фабрике.", "Он начал работать на фабрике."),
        (
            "После реформы численность стала снижаться.",
            "После реформы численность начала снижаться.",
        ),
        ("Он жил в доме, где работал отец.", "Он жил в доме, в котором работал отец."),
    ],
)
def test_local_runtime_preserves_offsets_and_reuses_analysis(
    runtime, original, expected
):
    prefix = "Часть первая.\n\n"
    text = prefix + original
    with parse_session():
        edits = source.edits(text, runtime)
        assert edits == source.edits(text, runtime)
    assert apply(text, edits) == prefix + expected
    for e in edits:
        assert words(text[e.start : e.end]) != words(e.text)
        assert e.kind.startswith("attested-") and e.start >= len(prefix)


@pytest.mark.parametrize(
    "text",
    [
        "Там можно было купить газеты.",
        "Деревня находилась в зоне обстрелов.",
        "Он чуть не стал заниматься спортом.",
        "Он имел своё дело.",
        "Он не был вынужден покинуть родину.",
        "Он побывал в «Доме, где работали учёные».",
        "«Он был вынужден покинуть город», — ответила она.",
        "Эти товары, представленные в магазинах, пользуются спросом.",
        "Всего в одной игре он забил 12 голов.",
        "Это было во время взрыва.",
        "Фирма находится в процессе ликвидации.",
        "Письмо отправили заказчику, который высказал замечания и потребовал ответа.",
        "Я побывал в городе Ровно, где работал отец.",
    ],
)
def test_local_runtime_rejects_ambiguous_contexts(runtime, text):
    assert not source.edits(text, runtime)
