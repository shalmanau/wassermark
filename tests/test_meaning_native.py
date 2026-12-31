"""Integrity, public channel cost and writer-only constraints."""

import re

import pytest

from wassermark.meaning_native import _working_part, prepare, write
from wassermark.meaning_protocol import recover as read
from wassermark.meaning_text import Edit, apply, words


def test_reject_artificial_carriers_and_quoted_material():
    source = "«Слово» (пример) 19 января на сайте https://test.ru, снова лето."
    proposed = []
    for old, new in (
        ("Слово", "Фраза"),
        ("пример", "случай"),
        ("19", "20"),
        ("января", "ЯНВАРЯ"),
        ("лето", "ле\u200bто"),
        ("лето", "ЛЕТО"),
        ("лето", "лето\nснова"),
        ("test", "web"),
        ("января", "в январе. Слова"),
    ):
        a = source.index(old)
        proposed.append(Edit(a, a + len(old), new))
    assert prepare(source, proposed) == ()


def test_nested_edits_do_not_inflate_capacity():
    source = "Ранее учёные разработали метод."
    opts = [
        Edit(0, 5, "Прежде", 1.0),
        Edit(0, 12, "Прежде учёные", 2.0),
        Edit(0, 12, "Учёные ранее", 1.1, "flex-test"),
    ]
    assert len(prepare(source, opts, compose=False)) == 2
    merged = prepare(source, opts)
    assert len(merged) == 3
    assert {apply(source, (e,)) for e in merged} == {
        "Прежде учёные разработали метод.",
        "Учёные ранее разработали метод.",
        "Учёные прежде разработали метод.",
    }


@pytest.mark.parametrize("message", ["test", "да", "6b53a971", "00000000", "ffffffff", "K.P!"])
def test_fully_blind_four_bytes(message):
    doc = " ".join(f"Автор {i} получил новую книгу." for i in range(94))
    ops = [Edit(*m.span(), "взял") for m in re.finditer("получил", doc)]
    packet = write(doc, message, prepare(doc, ops))
    assert packet and packet.edits and packet.text == apply(doc, packet.edits)
    assert words(doc) != words(packet.text)
    result = read(" ".join(packet.text.lower().split()))
    assert result.message == message and not result.corrected and not result.tentative


def test_do_not_silently_truncate_long_article():
    source = "Авторы показали библиотеку. " * 1500
    part = _working_part(source)
    assert len(words(part)) <= 2300 and part.endswith(".") and source.startswith(part)
    assert _working_part(" Обычное предложение. ") == " Обычное предложение. "
    assert write(source, "test", []) is None


def test_detached_historical_quote_is_left_intact():
    from wassermark.meaning_native import _protected_blocks

    source = (
        "Этнограф в своей книге пишет следующее:\n\n"
        "Подробности путешествия сохранились в дневнике.\n\nВторой абзац цитаты.\n\n"
        "Поздние годы\n\nПозднее вышла вторая книга."
    )
    protected = _protected_blocks(source)
    assert all(protected[source.index("Подробности") : source.index("дневнике")])
    assert protected[source.index("Подробности")] and protected[source.index("абзац")]
    assert not protected[source.index("Позднее")]


def test_moved_participle_must_not_be_replaced_by_a_relative_clause():
    source = "Он заметил дом, стоявший на холме."
    a = source.index("дом")
    b = source.index("стоявший")
    opts = [
        Edit(a, len(source) - 1, "стоявший на холме дом", 1.2, "flex-part"),
        Edit(b, b + 8, "который стоял", 1.0, "forms-relative"),
    ]
    assert len(prepare(source, opts)) == 2


def test_repeated_uppercase_name_survives_ambiguous_analysis():
    text = "Вчера Роза вернулась. Роза также выступила."
    a = text.rindex("Роза")
    assert not prepare(text, [Edit(a, a + 10, "Также роза", kind="flex-adverb-pre")])


def test_relative_and_repeated_determiner_after_additive():
    for clause in ("что это заметно.", "это написано пером.", "эти слова видны."):
        text = "Кроме того, " + clause
        assert not prepare(text, [Edit(0, 10, "Помимо этого", kind="construction-additive-intro")])


def test_repeating_one_noncarrier_word_pair_never_counts_as_unlimited_space():
    # Identical local neighbours in every sentence. The content-only change
    # disappears under both class projections and has a constant F contribution.
    t = " ".join(f"Учёные исследовали маршрут экспедиции номер {i}." for i in range(110))
    available = [Edit(*m.span(), "изучали") for m in re.finditer("исследовали", t)]
    assert write(t, "00ced13b", prepare(t, available)) is None


@pytest.mark.parametrize("protected", [True, False])
def test_longer_canonical_checks_and_legacy_compatibility(protected):
    from wassermark.meaning_literal import local_required
    from wassermark.meaning_protocol import read as archive
    from wassermark.meaning_text import encode

    doc = " ".join(f"Автор {i} получил новую книгу." for i in range(94))
    ops = [Edit(*m.span(), "взял") for m in re.finditer("получил", doc)]
    dropped = False
    for message in ("test", "да", "abc", "ym"):
        old = encode(doc, message, ops, protect=protected)
        assert old and archive(old.text).message == message
        dropped |= read(old.text) is None
        new = write(doc, message, prepare(doc, ops), protect=False)
        assert new and new.width == local_required(message)
        assert read(new.text).message == message
    assert dropped


@pytest.mark.parametrize(
    "a,b,kind",
    [
        ("после чего учёный", "учёный после чего", "flex-frame-subject"),
        ("с коллегой всё", "всё с коллегой", "flex-frame-subject"),
        ("сегодня", "в наши дни", "substitute"),
        ("сегодня", "в настоящее время", "forms-now"),
    ],
)
def test_preserve_relatives_and_temporal_scope(a, b, kind):
    source = "Они сообщили, что " + a + " закончилось."
    start = source.index(a)
    assert not prepare(source, [Edit(start, start + len(a), b, kind=kind)])


def test_reject_incompatible_adjacent_comparatives_and_reordered_chronology():
    t = "Аппарат весил более 12 кг."
    a, b = t.index("более"), t.index("12")
    items = prepare(t, [Edit(a, a + 5, "свыше", kind="one"), Edit(b, b + 2, "чем 12", kind="two")])
    assert len(items) == 2 and all("свыше чем" not in e.text for e in items)
    t = "Книги о рождении, браке и смерти."
    a, b = t.index("рождении"), t.index(" и ")
    assert not prepare(t, [Edit(a, b, "браке, рождении", kind="flex-group-NOUN2")])


def test_budget_chooses_only_verified_alternatives():
    t = " ".join(f"Автор {i} получил новую книгу." for i in range(94))
    ops = [Edit(*m.span(), "взял") for m in re.finditer("получил", t)]
    variants = {}
    msg = "1234abcd"
    actual = write(t, msg, prepare(t, ops), frontier=variants)
    assert actual and variants
    for method, (cost, packet) in variants.items():
        result = read(packet.text)
        assert cost > 0 and result.message == msg and result.method == method
    pick = min(variants, key=lambda k: variants[k][0] / (1.0 if k == "F" else 1.25))
    assert actual == variants[pick][1]
