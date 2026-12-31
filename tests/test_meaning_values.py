"""Model-independent checks for S165. See research/meaning_values for UDPipe."""

from pathlib import Path

import pytest

from wassermark import meaning_values as values
from wassermark.meaning_syntax import _Node
from wassermark.meaning_text import apply


@pytest.mark.parametrize(
    ("old", "new", "kind"),
    [
        ("три тысячи рублей", "3 тысячи рублей", "scale"),
        ("две тысячи рублей", "2000 рублей", "scale"),
        ("2 000 рублей", "две тысячи рублей", "scale"),
        ("один миллион рублей", "миллион рублей", "scale"),
        ("одну тысячу рублей", "тысячу рублей", "scale"),
        ("до 3 тысяч человек", "до трёх тысяч человек", "scale"),
        ("до 3 тысяч человек", "до 3000 человек", "scale"),
        ("около 4 млн евро", "около четырёх миллионов евро", "scale"),
        ("в размере 3 млн рублей", "в размере трёх миллионов рублей", "scale"),
        ("1,75 млн долларов", "1,75 миллиона долларов", "scale"),
        ("2,50 млрд евро", "2,50 миллиарда евро", "scale"),
        ("11 трлн рублей", "11 триллионов рублей", "scale"),
        ("18 млн долларов", "восемнадцать миллионов долларов", "scale"),
        ("21 млн рублей", "21 миллион рублей", "scale"),
        ("30 000 домов", "тридцать тысяч домов", "scale"),
        ("в 500 страниц", "в пятьсот страниц", "count"),
        ("на 20 минут", "на двадцать минут", "count"),
        ("в течение 48 часов", "в течение сорока восьми часов", "count"),
        ("до 200 лет", "до двухсот лет", "count"),
        ("пять лет", "5 лет", "count"),
        ("в 2 раза", "вдвое", "factor"),
        ("в 3 раза", "втрое", "factor"),
        ("в четыре раза", "вчетверо", "factor"),
        ("8 место", "восьмое место", "rank"),
        ("полтора года", "год с половиной", "half"),
        ("раз в день", "один раз в день", "once"),
        ("1980-е годы", "1980-х годах", "decade"),
        ("1980-х годов", "1980-х", "decade"),
        ("1990", "1990 года", "calendar"),
        ("Через неделю", "Неделю спустя", "elapsed"),
        ("Два года спустя", "Спустя два года", "elapsed"),
        ("в течение трёх лет", "три года", "span"),
        ("в течение последних двух недель", "последние две недели", "span"),
        ("в течение полутора лет", "полтора года", "span"),
        ("высотой 24 метра", "высотой в 24 метра", "measure"),
        ("в 45 км от", "в 45 километрах от", "unit"),
        ("21 м", "21 метр", "unit"),
        ("41 см", "41 сантиметр", "unit"),
        ("3 кг", "3 килограмма", "unit"),
        ("12 мм", "12 миллиметров", "unit"),
    ],
)
def test_complete_value_is_preserved(old, new, kind):
    assert values.equivalent(old, new, "values-" + kind)


@pytest.mark.parametrize(
    ("old", "new", "kind"),
    [
        ("30 тысяч рублей", "тридцать тысяч долларов", "scale"),
        ("3 тысячи рублей", "триста тысяч рублей", "scale"),
        ("3 тысячи рублей", "3 миллиона рублей", "scale"),
        ("3000 рублей", "3000 тысяч рублей", "scale"),
        ("3000 рублей", "3 тысячи евро", "scale"),
        ("3000 рублей", "три тысяч рублей", "scale"),
        ("3000 рублей", "две тысячи рублей", "scale"),
        ("2 млн долларов", "два миллиарда долларов", "scale"),
        ("2 млн евро", "две миллиона евро", "scale"),
        ("миллион рублей", "одна миллион рублей", "scale"),
        ("1,5 млн рублей", "1,50 миллиона рублей", "scale"),
        ("1,5 млн рублей", "1.5 миллиона рублей", "scale"),
        ("1,5 млн рублей", "15 миллионов рублей", "scale"),
        ("1,5 млн рублей", "5 миллионов рублей", "scale"),
        ("5 млн долларов", "пять миллионов новых долларов", "scale"),
        ("02 млн рублей", "2 миллиона рублей", "scale"),
        ("2 млн рублей", "2\u202fмиллиона рублей", "scale"),
        ("2 млн рублей", "2 миллиона рублеи\u0306", "scale"),
        ("2 млн рублей", "два миллиона рублей 3", "scale"),
        ("2 млн рублей", "два миллиона рублей.", "scale"),
        ("около 30 тысяч рублей", "до тридцати тысяч рублей", "scale"),
        ("3 тыс. рублей", "3 тысячи рублей", "scale"),
        ("от 3 до 5 лет", "от трёх до пяти лет", "count"),
        ("20 лет", "двадцать три года", "count"),
        ("26 дней", "двадцать пять дней", "count"),
        ("в течение 48 часов", "в течение сорок восемь часов", "count"),
        ("в течение 48 часов", "в течение сорока восьми минут", "count"),
        ("20 лет", "двадцать месяцев", "count"),
        ("в 2 раза", "втрое", "factor"),
        ("полтора года", "день с половиной", "half"),
        ("день спустя", "спустя месяц", "elapsed"),
        ("два года спустя", "спустя три года", "elapsed"),
        ("один раз в день", "раз в неделю", "once"),
        ("1990-х годах", "1991-е годы", "decade"),
        ("1991-х годах", "1991-е годы", "decade"),
        ("1990-е годы", "1990-х годов", "decade"),
        ("1990", "1991 года", "calendar"),
        ("1990", "1990-го", "calendar"),
        ("в течение трёх дней", "два дня", "span"),
        ("в течение трёх дней", "три года", "span"),
        ("в течение последних двух недель", "две недели", "span"),
        ("шириной 15 метров", "высотой в 15 метров", "measure"),
        ("в 45 км от", "в 45 метрах от", "unit"),
        ("в 45 км от", "в 45 километров от", "unit"),
        ("в 45 км от", "в 44 километрах от", "unit"),
        ("12 см", "12 миллиметров", "unit"),
        ("21 кг", "21 килограммов", "unit"),
        ("8 место", "седьмое место", "rank"),
        ("в 2 раза", "вдвое", "untrusted"),
        ("", "десять дней", "count"),
        ("10 дней", "10 дней", "count"),
    ],
)
def test_untrusted_or_changed_value_is_rejected(old, new, kind):
    assert not values.equivalent(old, new, "values-" + kind)


def test_wrong_family_and_non_strings_are_rejected():
    assert not values.equivalent("3 тысячи рублей", "3000 рублей", "forms-count")
    assert not values.equivalent("3 тысячи рублей", "3000 рублей", "values-count")
    assert not values.equivalent(None, "3000 рублей", "values-scale")
    assert not values.equivalent("число", "5" * 10000, "values-count")


def test_cross_check_all_simple_numerals():
    for n, (direct, genitive) in values._CARD.items():
        if n < 2:
            continue
        direct_noun = "часа" if n < 5 else "часов"
        for k in values._CARD:
            old = f"через {k} {direct_noun}"
            new = f"через {direct} {direct_noun}"
            assert values.equivalent(old, new, "values-count") == (k == n)
            assert values.equivalent(f"до {k} часов", f"до {genitive} часов", "values-count") == (
                k == n
            )


def test_all_round_thousands_distinguish_the_multiplier():
    for n in range(1, 1000):
        old = f"{n} 000 рублей"
        assert values.equivalent(old, f"{n}000 рублей", "values-scale") is False
        assert not values.equivalent(old, f"{n} млн рублей", "values-scale")


def test_no_model_for_empty_or_english(tmp_path):
    assert values.edits("", tmp_path) == []
    assert values.edits("Budget of 30 million dollars.", tmp_path) == []
    assert values.edits("Русский текст без количества.", tmp_path) == []


class _MoneyParser:
    """A fixed, local parse so coverage does not depend on downloaded data."""

    def parse(self, raw):
        if raw != ("Банк", "выделил", "три", "тысячи", "рублей", "."):
            return ()
        return (
            _Node("Банк", "банк", "NOUN", "Case=Nom", 1, "nsubj"),
            _Node("выделил", "выделить", "VERB", "Tense=Past", -1, "root"),
            _Node("три", "три", "NUM", "Case=Acc", 3, "nummod:gov"),
            _Node("тысячи", "тысяча", "NOUN", "Case=Gen|Number=Sing", 1, "obj"),
            _Node("рублей", "рубль", "NOUN", "Case=Gen|Number=Plur", 3, "nmod"),
            _Node(".", ".", "PUNCT", "", 1, "punct"),
        )


def test_whole_amount_offsets_and_consistent_style(monkeypatch):
    monkeypatch.setattr(values, "_load", lambda *_: _MoneyParser())
    sentence = "Банк выделил три тысячи рублей."
    text = "Сначала было тихо.\n\n" + sentence
    proposals = values.edits(text, Path("."))
    assert {e.text for e in proposals} == {"3 тысячи рублей", "3000 рублей"}
    for e in proposals:
        assert e.kind == "values-scale"
        assert text[e.start : e.end] == "три тысячи рублей"
        assert apply(text, [e]) == text.replace("три тысячи рублей", e.text)
    assert not values.edits(sentence + " " + sentence, Path("."))
    assert not values.edits("«" + sentence + "»", Path("."))
