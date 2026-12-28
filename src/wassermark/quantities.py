"""Small audited quantity extractor for the six registered teaching tasks.

English / Russian cardinals and common English, Russian and German unit names.
This is a finite grammar. It does not interpret equations, ranges or negation.
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
import re
from operator import mul
import unicodedata


_WORDS = {}
for group in (
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen",
    "ноль один два три четыре пять шесть семь восемь девять десять одиннадцать двенадцать тринадцать четырнадцать пятнадцать шестнадцать семнадцать восемнадцать девятнадцать",
):
    _WORDS.update({w: i for i, w in enumerate(group.split())})
for group in (
    "twenty thirty forty fifty sixty seventy eighty ninety",
    "двадцать тридцать сорок пятьдесят шестьдесят семьдесят восемьдесят девяносто",
):
    _WORDS.update({w: i * 10 for i, w in enumerate(group.split(), 2)})
_WORDS.update({w: 100 * i for i, w in enumerate(
    "сто двести триста четыреста пятьсот шестьсот семьсот восемьсот девятьсот".split(), 1)})
_WORDS.update({"одна": 1, "одно": 1, "две": 2, "нуль": 0, "hundred": 100})
_SCALES = {"thousand", "тысяча", "тысяч", "тысячи"}
_LEX = "|".join(sorted(set(_WORDS) | _SCALES, key=lambda x: (-len(x), x)))
_MENTION = re.compile(
    r"(?<!\w)(?P<digits>\d{1,3}(?:[ ,]\d{3})+(?:\.\d+)?|\d+(?:[.,]\d+)?)"
    rf"|(?<!\w)(?P<words>(?:{_LEX})\b(?:,?\s+(?:and\s+)?(?:{_LEX})\b)*)"
)
_WORD = re.compile(r"[a-zа-яё]+")


def cardinal(text: str) -> int:
    result = subtotal = 0
    for word in _WORD.findall(text):
        if word in _SCALES:
            result += max(subtotal, 1) * 1000
            subtotal = 0
        elif word == "hundred":
            subtotal = max(1, subtotal) * 100
        elif word != "and":
            subtotal += _WORDS[word]
    return result + subtotal


def numeral(text: str) -> Fraction:
    clean = text.replace(" ", "")
    if "," in clean:
        if re.fullmatch(r"[1-9]\d{0,2}(?:,\d{3})+(?:\.\d+)?", clean):
            clean = clean.replace(",", "")
        else:
            clean = clean.replace(",", ".")
    return Fraction(clean)


# Resolve long derived units before their individual components.
_METRE = r"(?:m|met(?:er|re)s?|м|метр(?:а|ов|ах|у|е)?|metern)"
_LITRE = r"(?:l|lit(?:er|re)s?|л|литр(?:а|ов|у|е|ах)?|litern)"
_SEC = r"(?:s|secs?|seconds?|с|сек|секунд[аыуе]?|sekunden?)"
_MIN = r"(?:min|mins|minutes?|мин|минут[аыуе]?|minuten?)"
_HOUR = r"(?:h|hrs?|hours?|ч|час(?:а|ов|у|е)?|stunden?)"
_PER = r"\s*(?:/|per|в|pro|a|an)\s*"
_UNITS = (  # tag, canonical factor, displayed expression
    ("speed", Fraction(5, 18), rf"(?:km|kilomet(?:er|re)s?|км|километр(?:а|ов)?){_PER}{_HOUR}|kph|kmh"),
    ("speed", 1, rf"{_METRE}{_PER}{_SEC}"),
    ("flow", Fraction(1, 60), rf"{_LITRE}{_PER}{_HOUR}"),
    ("flow", Fraction(1, 1000), rf"(?:ml|millilit(?:er|re)s?|мл){_PER}{_MIN}"),
    ("flow", 1, rf"{_LITRE}{_PER}{_MIN}"),
    ("area", 10000, r"ha|hectares?|г[ае]ктар(?:а|ов)?|га|hektar"),
    ("area", 1, rf"(?:square|sq\.?|квадратн(?:ый|ых|ого)|кв\.?)\s*{_METRE}|{_METRE}\s*(?:\^?2|squared)|quadratmeter[n]?"),
    ("volume", 1000, rf"(?:cubic|кубическ(?:ий|их|ого))\s*{_METRE}|{_METRE}\s*\^?3|kubikmeter[n]?"),
    ("volume", Fraction(1, 1000), r"ml|millilit(?:er|re)s?|мл|миллилитр(?:а|ов)?"),
    ("volume", 1, _LITRE),
    ("energy", 1000, r"kw\s*[·*]?\s*h|kilowatts?\s*hours?|квт\s*[·⋅*]?\s*ч|киловатт(?:а|ов)?\s*час(?:а|ов)?|kilowattstunden?"),
    ("energy", 1, r"w\s*[·*]?\s*h|watts?\s*hours?|вт\s*[·⋅*]?\s*ч|ватт(?:а|ов)?\s*час(?:а|ов)?|wattstunden?"),
    ("power", 1000, r"kw|kilowatts?|квт|киловатт(?:а|ов)?"),
    ("power", 1, r"w|watts?|вт|ватт(?:а|ов)?"),
    ("length", 1000, r"km|kilomet(?:er|re)s?|км|километр(?:а|ов)?"),
    ("length", Fraction(1, 100), r"cm|centimet(?:er|re)s?|см|сантиметр(?:а|ов)?"),
    ("length", 1, _METRE),
    ("mass", 1000, r"kg|kilograms?|кг|килограмм(?:а|ов)?|kilogramm"),
    ("mass", 1, r"g|grams?|г|грамм(?:а|ов)?|gramm"),
    ("time", Fraction(1, 1000), r"ms|milliseconds?|мс|миллисекунд[аыуе]?"),
    ("time", 3600, _HOUR),
    ("time", 60, _MIN),
    ("time", 1, _SEC),
    ("usd", Fraction(1, 100), r"cents?|цент(?:а|ов)?"),
    ("usd", 1, r"usd|(?:us\s*)?dollars?|доллар(?:а|ов)?|us\s*dollar|\$"),
    ("count", 1, r"tickets?|attendees?|visitors?|guests?|admissions?|people|лофов|бухан(?:ка|ок|ки)|билет(?:а|ов)?|посетител(?:ь|я|ей)|человек[а]?|loaf|loaves|brote[n]?|karten|eintrittskarten"),
)
_TOKENS = tuple((tag, factor, re.compile(r"(?:" + expr + r")(?!\w)")) for tag, factor, expr in _UNITS)
_PREFIX = re.compile(r"(?:\$|\busd)\s*$")


@dataclass(frozen=True)
class Mention:
    raw: Fraction
    digits: bool
    quantities: tuple[tuple[str, Fraction], ...]


def normalized(text: str) -> str:
    lowered = unicodedata.normalize("NFKC", text).casefold()
    return re.sub(r"[-‐‑–—]", " ", lowered)


def mentions(text: str):
    clean = normalized(text)
    for found in _MENTION.finditer(clean):
        token = found.group()
        digits = found.group("digits") is not None
        try:
            if len(token) > 160:
                continue
            value = numeral(token) if digits else Fraction(cardinal(token))
        except (ValueError, ZeroDivisionError):
            continue
        lead = clean[max(0, found.start() - 12):found.start()]
        if _PREFIX.search(lead):
            quantities = (("usd", value),)
        else:
            tail = clean[found.end():found.end() + 64].lstrip()
            quantities = ()
            for tag, factor, pattern in _TOKENS:
                if pattern.match(tail):
                    quantities = ((tag, value * factor),)
                    break
        yield Mention(value, digits, quantities)


@dataclass(frozen=True)
class Domain:
    name: str
    x: range
    y: range
    tags: tuple[str, str, str]
    display: tuple[str, str, str]
    factors: tuple[int, int, int] = (1, 1, 1)

    def values(self, index: int) -> tuple[int, int, int]:
        if not 0 <= index < len(self.x) * len(self.y):
            raise IndexError(index)
        u, v = divmod(int(index), len(self.y))
        a, b = self.x[u], self.y[v]
        return a, b, a * b

    def quantities(self, index: int) -> tuple[tuple[str, int], ...]:
        """Tags denote common physical units across all domains."""
        return tuple(zip(self.tags, map(mul, self.values(index), self.factors)))
