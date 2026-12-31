import pytest

from wassermark.meaning_care import Care
from wassermark.meaning_text import Edit


def valid(text, before, after, kind):
    pos = text.index(" и ") + 1 if before == "и" else text.index(before)
    return Care(text).valid(Edit(pos, pos + len(before), after, kind=kind))


@pytest.mark.parametrize(
    "old,case,expected",
    [
        ("аудитории", "которой", False),  # singular locative or plural accusative
        ("комнате", "которой", True),
        ("театре", "котором", True),
        ("здании", "котором", True),
        ("театре", "которой", False),
        ("абзаце", "которой", False),
        ("Осло", "которой", False),
    ],
)
def test_locative(old, case, expected):
    pytest.importorskip("pymorphy3")
    assert valid(f"В {old}, где было тепло.", "где", "в " + case, "forms-place") == expected


def test_repeated_government_and_chained_predicates():
    pytest.importorskip("pymorphy3")
    assert not valid("В связи с рождением и переездом.", "и", "и в", "forms-repeat")
    assert valid("В доме и саду.", "и", "и в", "forms-repeat")
    assert not valid(
        "Я увидел ученика, который вошёл в дом и позвонил.",
        "который вошёл",
        "вошедшего",
        "forms-participle",
    )
    assert valid(
        "Я увидел ученика, который вошёл в дом.", "который вошёл", "вошедшего", "forms-participle"
    )
    assert not valid("Вновь выбранная глава.", "Вновь", "Снова", "substitute")


def test_chronological_records_and_appositions():
    lines = [f"{d} марта эксперты приняли решение." for d in (1, 2, 3, 4)]
    assert not valid("\n".join(lines), "1 марта эксперты", "Эксперты 1 марта", "flex-time-postverb")
    assert valid(lines[0], "1 марта эксперты", "Эксперты 1 марта", "flex-time-postverb")
    t = "Основанная писателем группа Новый день"
    assert not valid(t, t, "Группа, основанная писателем, Новый день", "construction-part-after")
