from itertools import product
import math
import random

import pytest

from wassermark.prose_variants import VariantError, apply, capacity, collect, read


def assert_cycle(text, digits):
    before = collect(text)
    result = apply(text, digits)
    assert read(result) == list(zip(digits, [len(s.variants) for s in before], strict=True))
    assert apply(result, [s.current for s in before]) == text
    assert [s.family for s in collect(result)] == [s.family for s in before]
    return result


@pytest.mark.parametrize("text", [
    "Через год Анна Михайловна уехала за рубеж.",
    "В 2004 году он увлёкся музыкой.",
    "В 2009 году он преподавал физику.",
    "В 2018 году Иван Сергеевич Белов работал в должности директора.",
    "По окончании университета он переехал в Минск.",
    "В возрасте 18 лет она поступила в медицинский колледж.",
    "Он несколько лет работал в больнице.",
    "С детства Максим любил музыку.",
    "Первую книгу Иван опубликовал в журнале «Родник».",
    "Сначала она обучалась в гимназии, а затем стала работать в музее.",
    "Через два года она вернулась домой.",
    "На протяжении пяти лет он принимал участие в экспедициях.",
    "В 2010 году она окончила школу и поступила в институт.",
])
def test_local_round_trips(text):
    slots = collect(text)
    assert slots
    assert all(text[s.start:s.end] == s.variants[s.current] for s in slots)
    assert all(a.end <= b.start for a, b in zip(slots, slots[1:]))
    indices = product(*(range(len(s.variants)) for s in slots))
    outputs = {assert_cycle(text, d) for d in indices}
    assert math.prod(len(s.variants) for s in slots) == len(outputs)
    assert capacity(text) == len(outputs).bit_length()-1


def test_private_original_not_needed():
    after = "В 2017 году Ирина трудилась в школе."
    assert assert_cycle(after, [1, 0]) == "Ирина в 2017 году работала в школе."
    assert read("Ирина в 2017 году работала в школе.") == [(1, 2), (0, 2)]


def test_sensitive_context():
    for text in (
        "", "Случайный текст.", "Только в 2000 году он окончил школу.",
        "Возможно, она переехала в Москву.", "Иван не был знаком с автором.",
        "В 1999 году она не участвовала в конкурсе.", "Сумма равна 5.",
        "Он окончил школу и гимназию.", "Она преподавала физику и информатику.",
        "«В 2011 году он переехал в Пермь».", "См. https://x.org/затем.",
        "Он переехал на велосипеде через мост.", "Мы встретились на год позже.",
        "В одном слове несколько-лет.", "Он появился на свет фар.",
    ):
        assert collect(text) == []
        assert apply(text, []) == text
    x = "Она сказала «В 2005 году я окончила школу». Через год она переехала в Москву."
    assert apply(x, [0, 1]).startswith('Она сказала «В 2005 году я окончила школу».')


def test_invalid_choice_and_nonoverlapping_names():
    text = "Пётр Николаевич Сизов родился 12 января 1990 года. Позже он учился в лицее."
    slots = collect(text)
    rng = random.Random(4747)
    for _ in range(20):
        output = assert_cycle(text, [rng.randrange(len(s.variants)) for s in slots])
        assert output.startswith("Пётр Николаевич Сизов ")
        assert "12 января 1990 года" in output
    for invalid in [[], [0] * (len(slots)+1),
                    [-1] * len(slots), [True] * len(slots), [1.0] * len(slots)]:
        with pytest.raises(VariantError):
            apply(text, invalid)


@pytest.mark.parametrize("short,full",[
    ("В пятнадцать лет","В возрасте пятнадцати лет"),
    ("В семь лет","В возрасте семи лет"),
    ("В три года","В возрасте трёх лет"),
    ("В двенадцать лет","В возрасте двенадцати лет"),
    ("В восемьдесят лет","В возрасте восьмидесяти лет"),
    ("В 11 лет","В возрасте 11 лет"),
    ("В 21 год","В возрасте 21 года"),
    ("В 24 года","В возрасте 24 лет"),
])
def test_age_declension(short, full):
    suffix=" он впервые прошёл на байдарке по реке."
    assert assert_cycle(short+suffix, [1])==full+suffix
    assert assert_cycle(full+suffix, [0])==short+suffix
    # When a time phrase and subject are reordered, its case must still
    # depend only on whether the noun «возраст» is present.
    original=short+" он уехал домой."
    forms=collect(original)[0].variants
    assert full+" он" in forms
    assert "Он "+full.lower() in forms
    for i in range(len(forms)):
        assert_cycle(original,[i])


def test_invalid_age_not_used():
    for age in ("В 22 лет", "В возрасте пятнадцать лет", "В возрасте 21 год",
                "В возрасте две недели", "В 113 лет", "В 14 года"):
        assert not collect(age+" он впервые прошёл на байдарке по реке.")


@pytest.mark.parametrize("age",["трёх", "четырёх"])
def test_age_retyped_e(age):
    text=f"В возрасте {age} лет он впервые прошёл на байдарке по реке."
    typed=text.replace("ё","е")
    assert read(text)==read(typed)==[(1,2)]
    assert apply(typed,[1])==typed
    assert apply(text,[0]).replace("ё","е")==apply(typed,[0])
