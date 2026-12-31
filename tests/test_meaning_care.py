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


def test_moved_participle_does_not_detach_noun_complement():
    pytest.importorskip("pymorphy3")
    assert not valid("Возросший спрос на жильё", "Возросший спрос на",
                     "Спрос, возросший, на", "construction-part-after")
    assert valid("Основанный мастером завод работал", "Основанный мастером завод работал",
                 "Завод, основанный мастером, работал", "construction-part-after")


def test_participle_does_not_split_a_noun_pair():
    pytest.importorskip("pymorphy3")
    old = "чумы, разразившейся в Москве"
    new = "разразившейся в Москве чумы"
    assert not valid("Из-за эпидемии " + old + ".", old, new, "flex-part")
    assert valid("Из-за " + old + ".", old, new, "flex-part")


def test_membership_deadlines_and_coordination():
    pytest.importorskip("pymorphy3")
    assert not valid("Так вышло, но только чтобы не опоздать.", "только", "лишь", "substitute")
    assert not valid("В составе делегации, в числе студентов.", "в числе", "среди", "substitute")
    assert not valid("Недалеко до открытия.", "Недалеко", "Неподалёку", "substitute")
    assert not valid("В парке и окрестностях встретили людей.", "и", "и в", "forms-repeat")
    old = "на некоторое время открытие станции"
    assert not valid("Так, " + old + " перенесли.", old,
                     "открытие станции на некоторое время", "flex-frame-subject")
    old = "реформы, развития"
    assert not valid("Я был на Конференции по " + old + " и науке.", old,
                     "развития, реформы", "flex-group-NOUN2")


def test_preserve_coordinated_parts_and_adverb_complements():
    pytest.importorskip("pymorphy3")
    assert not valid("Выделили деньги для ремонта дорог и мостов.", "и", "и для", "forms-repeat")
    assert not valid("Тепло заметно влияет на лёд.", "влияет", "оказывает влияние", "forms-analytical")
    assert not valid("Книга, изданная в марте и переведённая в июне.",
                     "изданная", "которая была издана", "forms-relative")
    assert valid("Книга, изданная в марте.", "изданная", "которая была издана", "forms-relative")


def test_alternatives_aspect_and_unreliable_initialisms():
    pytest.importorskip("pymorphy3")
    old = "фрукты, овощи"
    assert not valid("Купите " + old + " или орехи.", old, "овощи, фрукты", "flex-group-NOUN3")
    assert not valid("Они участвовали в совещании.", "участвовали", "приняли участие", "substitute")
    assert valid("Они участвовали в совещании.", "участвовали", "принимали участие", "substitute")
    assert not valid("Участники НКО, получившие гранты.", "НКО, получившие гранты",
                     "получившие гранты НКО", "flex-part")
