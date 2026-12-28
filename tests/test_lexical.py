"""Regression cases for editorial choices. No model or corpus is required."""

import itertools
from dataclasses import FrozenInstanceError
import math
import re

import pytest

from wassermark.lexical import _RULES, lexical_slots


def options(text):
    return {t for s in lexical_slots(text) for t in s.choices}


@pytest.mark.parametrize(("text", "variant"), [
    ("Важна основная причина события.", "главная"),
    ("Речь идёт об основной причине события.", "главной"),
    ("От основной причины зависит решение.", "главной"),
    ("Основной фактор пока неизвестен.", "Главный"),
    ("Простой метод подходит для школы.", "Несложный"),
    ("Я пользуюсь простым методом.", "несложным"),
    ("Мы сравнили разные способы.", "различные"),
    ("Я использую метод подстановки.", "применяю"),
    ("Этот метод используется для измерения.", "применяется"),
    ("Исследования показывают, что это верно.", "демонстрируют"),
    ("Важно отметить, что перед нами гипотеза.", "Важно заметить"),
    ("Температура ниже, потому что наступила ночь.", "поскольку"),
    ("С помощью линейки измеряют длину.", "При помощи"),
    ("Это означает, что объект неподвижен.", "Это значит"),
    ("Скорость растёт за счёт ускорения.", "увеличивается"),
    ("Как правило, вода замерзает зимой.", "Обычно"),
    ("Чтобы узнать причину, поставим опыт.", "Для того чтобы"),
    ("Также важно проверить версию.", "Кроме того,"),
    ("Это играет важную роль в развитии растения.", "имеет большое значение"),
])
def test_local_agreement(text, variant):
    assert variant in options(text)


@pytest.mark.parametrize("text", [
    "Нет, это не только тепло, но и свет.",
    "Не нужно менять отрицание.",
    "Простое вещество состоит из атомов одного элемента.",
    "Скорость падения свободного тела.",
    "Основной закон государства.",
    "Поставили в первую очередь у входа.",
    "Сомнения в действительности документа.",
    "Играет важную роль в спектакле.",
    "Встреча проходит в кафе «На самом деле».",
    "Рассмотрим код `например, x`.",
    "«Например, можно так».",
    'Он сказал: "Например, возьми хлеб".',
    "Название: Например, тест.",
    "https://example.org/например,",
    "1. Например, первый вариант.",
    "• Например, первый вариант.",
    "```\nНапример, первый вариант.\n```",
    "Цена товара сто рублей.",
    "К примеру задачи стоит обратиться позднее.",
    "Что бы вы ни сказали, я проверю.",
    "Может привести к проблемам со здоровьем, таким как бессонница.",
    "Может вызвать ошибки в расчёте.",
    "Эти методы моделирования.",
    "Это правило перевода чисел.",
    "Кроме того, метод также важен.",
    "Так решили, потому что так удобно.",
    "В кабинете намного холоднее.",
    "Принцип работы прост.",
    "В тексте НАПРИМЕР, аббревиатура.",
    "",
])
def test_reject_ambiguous_contexts(text):
    assert not lexical_slots(text)


def test_literal_spans_and_costs():
    text = "Например, это значит, что нужны разные методы. Обычно используются разные подходы."
    slots = lexical_slots(text)
    assert len(slots) >= 5
    with pytest.raises(FrozenInstanceError):
        slots[0].start = 1
    end = 0
    for s in slots:
        assert end <= s.start < s.end <= len(text)
        assert s.choices[s.current] == text[s.start:s.end]
        assert len(s.choices) == len(s.costs) >= 2
        for i, cost in enumerate(s.costs):
            assert math.isfinite(cost)
            assert (cost == 0) if i == s.current else (cost > 0)
        end = s.end
    assert lexical_slots(text) == slots
    assert lexical_slots(text, "en") == []


def test_word_channel_distinguishes_choices():
    def signature(text):
        return sorted(re.findall("[а-я]+", text.lower().replace("ё", "е")))

    for r in _RULES:
        for a, b in itertools.combinations(r.forms, 2):
            assert signature(a) != signature(b)
            assert all(ch.isalpha() or ch in " ," for ch in a + b)


def test_outer_punctuation_never_encodes_a_choice():
    text = "Обычно это работает. Например, так можно поступить."
    slots = lexical_slots(text)
    assert [s.family for s in slots] == ["usual", "example"]
    for s in slots[::-1]:
        text = text[:s.start] + s.choices[1] + text[s.end:]
    assert text == "Как правило, это работает. К примеру, так можно поступить."
    assert [s.family for s in lexical_slots(text)] == ["usual", "example"]
