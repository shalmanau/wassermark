"""Conservative Russian quantity alternatives on the writer side (S165).

All digit-changing proposals reserve the counted noun and a local governor.
A separate, model-free check reads both complete spans, including the unit.
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path
import re
from typing import NamedTuple

from .meaning_editor import sentences
from .meaning_mentions import _protected
from .meaning_syntax import _TOKEN, _load, _morphology
from .meaning_text import Edit, words


# Direct and genitive forms of single-word cardinals. Don't spell parts of
# compounds such as "двадцать три" separately.
_CARD = {
    1: ("один", "одного"),
    2: ("два", "двух"),
    3: ("три", "трёх"),
    4: ("четыре", "четырёх"),
    5: ("пять", "пяти"),
    6: ("шесть", "шести"),
    7: ("семь", "семи"),
    8: ("восемь", "восьми"),
    9: ("девять", "девяти"),
    10: ("десять", "десяти"),
    11: ("одиннадцать", "одиннадцати"),
    12: ("двенадцать", "двенадцати"),
    13: ("тринадцать", "тринадцати"),
    14: ("четырнадцать", "четырнадцати"),
    15: ("пятнадцать", "пятнадцати"),
    16: ("шестнадцать", "шестнадцати"),
    17: ("семнадцать", "семнадцати"),
    18: ("восемнадцать", "восемнадцати"),
    19: ("девятнадцать", "девятнадцати"),
    20: ("двадцать", "двадцати"),
    30: ("тридцать", "тридцати"),
    40: ("сорок", "сорока"),
    50: ("пятьдесят", "пятидесяти"),
    60: ("шестьдесят", "шестидесяти"),
    70: ("семьдесят", "семидесяти"),
    80: ("восемьдесят", "восьмидесяти"),
    90: ("девяносто", "девяноста"),
    100: ("сто", "ста"),
    200: ("двести", "двухсот"),
    300: ("триста", "трёхсот"),
    400: ("четыреста", "четырёхсот"),
    500: ("пятьсот", "пятисот"),
    600: ("шестьсот", "шестисот"),
    700: ("семьсот", "семисот"),
    800: ("восемьсот", "восьмисот"),
    900: ("девятьсот", "девятисот"),
}
_NUM = {word.replace("ё", "е"): n for n, forms in _CARD.items() for word in forms}
_NUM.update(одна=1, одну=1, одной=1, две=2)
_SCALE = {
    10**3: ("тысяча", "тысячи", "тысяч", ""),
    10**6: ("миллион", "миллиона", "миллионов", "млн"),
    10**9: ("миллиард", "миллиарда", "миллиардов", "млрд"),
    10**12: ("триллион", "триллиона", "триллионов", "трлн"),
}
_MULT = {word: m for m, forms in _SCALE.items() for word in forms if word}
_MULT["тысячу"] = 1000
_GEN = frozenset("до из после без около порядка свыше более менее для среди".split())
_DURATIVE = {("в", "течение"), ("на", "протяжении")}
_GOVERNED = _DURATIVE | {("в", "размере")}
_DIRECT = frozenset("через за на в спустя примерно почти всего".split())
_MONEY = frozenset(
    "рублей долларов евро фунтов юаней франков марок иен йен гривен крон рупий тенге злотых".split()
)
_TIME = frozenset("секунда минута час день неделя месяц год раз".split())
_PERIODS = {
    "секунд": "секунды",
    "минут": "минуты",
    "часов": "часа",
    "дней": "дня",
    "недель": "недели",
    "месяцев": "месяца",
    "лет": "года",
    "сезонов": "сезона",
    "десятилетий": "десятилетия",
}
_ONGOING = frozenset(
    "жить проживать служить работать учиться руководить возглавлять оставаться "
    "выступать находиться действовать существовать состоять являться".split()
)
_NOT_COUNT = frozenset(
    (
        "век столетие ранг тур сезон место этажный пункт класс глава номер статья "
        "январь февраль март апрель май июнь июль август сентябрь октябрь ноябрь декабрь "
        "тыс млн млрд трлн тысяча миллион миллиард триллион руб "
        "узел ватт вольт ампер байт килобайт мегабайт гигабайт герц"
    ).split()
)
_SHORT_UNIT = frozenset("руб дол коп экз чел шт тыс млн млрд трлн мес мин сек".split())
_DECADE = re.compile(r"(?:1[0-9]{2}|20[0-9])0-(?:х|е)")
_MEASURES = {
    "высотой": {"метр", "километр", "сантиметр", "этаж"},
    "длиной": {"метр", "километр", "сантиметр", "миллиметр"},
    "шириной": {"метр", "километр", "сантиметр", "миллиметр"},
    "глубиной": {"метр", "километр", "сантиметр"},
    "продолжительностью": _TIME - {"раз"},
    "длительностью": _TIME - {"раз"},
}
_METRIC = {"кг": "килограмм", "км": "километр", "см": "сантиметр", "мм": "миллиметр", "м": "метр"}
_METRIC_DATA = re.compile(
    r"\b\d+ +(?:кг|км|мм|см|м|килограмм\w*|(?:кило|милли|санти)?метр\w*)\b", re.I
)
_ELAPSED = frozenset("год полгода месяц неделю день сутки час минуту".split())
_PAIRS = {
    "once": {"раз в " + p: "один раз в " + p for p in "день неделю месяц год сутки час".split()},
    "half": {
        "полтора года": "год с половиной",
        "полтора месяца": "месяц с половиной",
        "полтора часа": "час с половиной",
        "полтора дня": "день с половиной",
        "полторы недели": "неделю с половиной",
    },
    "factor": {"в 2 раза": "вдвое", "в 3 раза": "втрое", "в четыре раза": "вчетверо"},
}
_RANK = (
    "",
    "первое",
    "второе",
    "третье",
    "четвёртое",
    "пятое",
    "шестое",
    "седьмое",
    "восьмое",
    "девятое",
    "десятое",
    "одиннадцатое",
    "двенадцатое",
)
_PAIRS["rank"] = {f"{n} место": word + " место" for n, word in enumerate(_RANK) if n}
_CYR = re.compile("[а-яё]{2,36}")
_DIGIT = re.compile("[1-9][0-9]{0,2}")
_NUMBER = re.compile(r"(?:[1-9][0-9]{0,2}|0),[0-9]{1,3}")
_BARE = re.compile("[1-9][0-9]{0,2}000")
_MONTH = re.compile(
    r"января|февраля|марта|апреля|мая|июня|июля|августа|сентября|октября|ноября|декабря"
)


def _small(word):
    if _DIGIT.fullmatch(word):
        return int(word)
    return _NUM.get(word.replace("ё", "е"))


def _spoken(n, gen, female=False):
    """Inflect both parts of an admitted compound time count."""
    if n > 20 and n < 100 and n % 10:
        return _CARD[n // 10 * 10][gen] + " " + _CARD[n % 10][gen]
    return "две" if n == 2 and female and not gen else _CARD[n][gen]


def _one(scale, gen, acc):
    if scale == 1000:
        return "одной" if gen else ("одну" if acc else "одна")
    return "одного" if gen else "один"


def _metric_form(unit, n, locative=False):
    head = _METRIC[unit]
    if n % 10 == 1 and n % 100 != 11:
        return head + ("е" if locative else "")
    if locative:
        return head + "ах"
    if n % 10 in (2, 3, 4) and n % 100 not in (12, 13, 14):
        return head + "а"
    return head + "ов"


def _short_duration(phrase):
    """Keep the original period, inflecting both numeral and unit."""
    parts = phrase.split(" ")
    if len(parts) not in {4, 5} or tuple(parts[:2]) not in _DURATIVE:
        return
    word, unit = parts[-2:]
    if unit not in _PERIODS or len(parts) == 5 and parts[2] != "последних":
        return
    prefix = "последние " if len(parts) == 5 else ""
    feminine = unit in {"секунд", "минут", "недель"}
    if word == "нескольких":
        return prefix + "несколько " + unit
    if word == "полутора" and not prefix:
        return ("полторы " if feminine else "полтора ") + _PERIODS[unit]
    n = _small(word)
    if n not in _CARD or n < 2 or word.replace("ё", "е") != _CARD[n][1].replace("ё", "е"):
        return
    return prefix + _spoken(n, False, feminine) + " " + (_PERIODS[unit] if n < 5 else unit)


def _ending(n, scale, gen, acc):
    one, few, many, _ = _SCALE[scale]
    if n % 10 == 1 and n % 100 != 11:
        if gen:
            return few
        return "тысячу" if acc and scale == 1000 else one
    if not gen and n % 10 in (2, 3, 4) and n % 100 not in (12, 13, 14):
        return few
    return many


def _amount(raw, scaled):
    """Read an entire amount as (governor, value, unchanged noun phrase).

    A decimal must keep its exact coefficient, comma and scale. An integer
    may use a complete 000 group. A bare decimal tail is never a numeral.
    """
    parts = raw.split(" ")
    if tuple(parts[:2]) in _GOVERNED:
        prefix = " ".join(parts[:2])
        parts = parts[2:]
    else:
        prefix = parts.pop(0) if parts[0] in _GEN | _DIRECT else ""
    if not parts or not parts[0]:
        return
    gen = prefix in _GEN or tuple(prefix.split()) in _GOVERNED
    first = parts.pop(0)
    n = _small(first)
    grouped = parts and parts[0] == "000"
    if scaled:
        if grouped or _BARE.fullmatch(first):
            if grouped:
                if not _DIGIT.fullmatch(first):
                    return
                parts.pop(0)
                n *= 1000
            else:
                n = int(first)
        else:
            if first in _MULT:
                if first not in {"тысяча", "тысячу", "миллион", "миллиард", "триллион"}:
                    return
                scale = _MULT[first]
                n = scale
            else:
                if not parts or parts[0] not in _MULT:
                    return
                name = parts.pop(0)
                scale = _MULT[name]
                if _NUMBER.fullmatch(first):
                    if name not in _SCALE[scale][1::2]:
                        return
                    n = (first, scale)
                elif n:
                    acc = name == "тысячу"
                    target = _ending(n, scale, gen, acc)
                    if name not in {target, _SCALE[scale][3]}:
                        return
                    if not first.isdecimal():
                        spoken = _one(scale, gen, acc) if n == 1 else _spoken(n, gen, scale == 1000)
                        if first.replace("ё", "е") != spoken.replace("ё", "е"):
                            return
                    n *= scale
                else:
                    return
    else:
        if not n or n < 2:
            return
        if not first.isdecimal() and parts and _small(parts[0]):
            last = _small(parts[0])
            if not (20 <= n <= 90 and n % 10 == 0 and 5 <= last <= 9):
                return
            n += last
            first += " " + parts.pop(0)
        if n not in _CARD and not (20 < n < 100 and n % 10 >= 5):
            return
        if not first.isdecimal():
            if _spoken(n, gen, first == "две").replace("ё", "е") != first.replace("ё", "е"):
                return
    if not 1 <= len(parts) <= 2 or any(
        not _CYR.fullmatch(w) or w in _MULT or _small(w) for w in parts
    ):
        return
    return prefix, n, tuple(parts)


def equivalent(old: str, new: str, kind: str) -> bool:
    """Check a whole proposal, without the document, parser or message."""
    if not all(isinstance(s, str) and 0 < len(s) <= 180 for s in (old, new, kind)):
        return False
    if not kind.startswith("values-") or words(old) == words(new):
        return False
    key = kind[7:]
    a, b = old.lower(), new.lower()
    if a.replace(" ", "") == b.replace(" ", ""):
        return False
    if key in {"count", "scale"}:
        left = _amount(a, key == "scale")
        return left is not None and left == _amount(b, key == "scale")
    if key in _PAIRS:
        pairs = _PAIRS[key]
        return pairs.get(a) == b or pairs.get(b) == a
    if key == "span":
        return _short_duration(a) == b
    if key == "unit":
        short, long = sorted((a, b), key=len)
        locative = short.startswith("в ") and short.endswith(" от")
        core = short[2:-3] if locative else short
        n, _, abbreviation = core.partition(" ")
        if not _DIGIT.fullmatch(n) or abbreviation not in _METRIC:
            return False
        target = n + " " + _metric_form(abbreviation, int(n), locative)
        return long == ("в " + target + " от" if locative else target)
    if key == "decade":
        # Preserve the original hyphen and four-digit decade. A genitive
        # can lose its noun only inside an overt calendar expression.
        pattern = r"((?:1[0-9]{2}|20[0-9])0)-(е годы|х годах|х годов|х|е)"
        x, y = re.fullmatch(pattern, a), re.fullmatch(pattern, b)
        return bool(
            x
            and y
            and x[1] == y[1]
            and {x[2], y[2]}
            in ({"х годах", "е годы"}, {"х", "х годов"}, {"х", "х годах"}, {"е", "е годы"})
        )
    if key == "calendar":
        return bool(re.fullmatch(r"(?:1[0-9]{3}|20[0-9]{2})", a) and b == a + " года")
    if key == "measure":
        short, long = sorted((a, b), key=len)
        term, _, rest = short.partition(" ")
        return (
            term in _MEASURES
            and long == f"{term} в {rest}"
            and bool(re.fullmatch(r"(?:[1-9][0-9]{0,2}|[а-яё]+) [а-яё]+", rest))
        )
    if key == "elapsed":
        if a.startswith("спустя "):
            a, b = b, a
        if b.startswith("спустя ") and a == b[7:] + " спустя":
            period = b[7:]
            if period in _ELAPSED:
                return True
            numeral, _, unit = period.partition(" ")
            return bool(
                (_small(numeral) or numeral == "несколько")
                and (unit in _PERIODS or unit in _PERIODS.values())
            )
        return any({a, b} <= {f"через {p}", f"спустя {p}", f"{p} спустя"} for p in _ELAPSED)
    return False


class _Option(NamedTuple):
    a: int
    b: int
    new: str
    kind: str
    cost: float = 1.1


def _plural(t, i):
    """A governed, countable word, never an abbreviated or named unit."""
    return (
        i < len(t)
        and t[i].pos == "NOUN"
        and _CYR.fullmatch(t[i].word)
        and len(t[i].word) >= 3
        and not t[i].named
        and t[i].word not in _SHORT_UNIT
        and t[i].lemma not in _NOT_COUNT
        and "Abbr=Yes" not in t[i].feats
        and (
            t[i].word in _MONEY
            or (
                "Case=Gen" in t[i].feats
                and "Number=Plur" in t[i].feats
                and any(
                    p.is_known
                    and p.tag.POS == "NOUN"
                    and p.tag.case == "gent"
                    and p.tag.number == "plur"
                    for p in _morphology().parse(t[i].word)
                )
            )
        )
    )


def _governor(t, w, i, host):
    """Return a known case from an overt marker or a direct argument."""
    if i == 0:
        return "nom" if t[host].rel.startswith("nsubj") else None
    prev = w[i - 1]
    if prev in _GEN or i >= 2 and w[i - 2 : i] in _GOVERNED:
        return "gen"
    if prev == "последние" and i >= 2 and w[i - 2] == "за":
        return "acc"
    if prev in {"за", "на", "через", "в", "спустя"}:
        return "acc"
    if t[i - 1].pos in {"ADP", "ADJ", "DET", "NUM", "CCONJ", "SCONJ", "PROPN"}:
        return
    noun = t[host]
    if any(n.head == host and n.rel in {"case", "det", "amod", "conj", "cc"} for n in t[:i]):
        return
    if noun.rel.startswith("nsubj"):
        return "nom"
    if noun.head < 0 or t[noun.head].pos != "VERB":
        return
    if any(n.word.lower() == "не" and n.head == noun.head for n in t):
        return
    if t[noun.head].lemma in {"достигнуть", "достичь", "достигать", "лишить", "требовать"}:
        return
    if (
        noun.rel == "obj"
        or noun.rel == "obl"
        and (
            noun.lemma in _TIME
            or t[noun.head].lemma
            in {
                "составить",
                "составлять",
                "получить",
                "получать",
                "набрать",
                "выиграть",
                "проиграть",
                "совершить",
                "совершать",
                "отразить",
                "купить",
                "приобрести",
                "выпустить",
                "выделить",
                "потратить",
            }
        )
    ):
        return "acc"


def _money_scale(t, w, i, done):
    """Recognise the full scale before a currency or another measured noun."""
    word = w[i]
    n = _small(word)
    j = i + 1
    grouped = w[j] == "000"
    if grouped:
        if not _DIGIT.fullmatch(word):
            return
        j += 1
    if grouped or _BARE.fullmatch(word):
        if not grouped:
            n = int(word) // 1000
        scale, name = 1000, ""
    elif word in _MULT:
        if word not in {"миллион", "миллиард", "триллион", "тысяча", "тысячу"}:
            return
        n, scale, name, j = 1, _MULT[word], word, i + 1
    elif w[j] in _MULT and (n or _NUMBER.fullmatch(word)):
        scale, name = _MULT[w[j]], w[j]
        j += 1
    else:
        return
    k = j
    if k < len(t) and t[k].pos == "ADJ" and "Case=Gen" in t[k].feats:
        k += 1
    if not _plural(t, k):
        return
    if not name and (t[i].head not in {j, k, i + 1} or not t[i].rel.startswith("nummod")):
        return
    if word in _MULT and w[k] not in _MONEY:
        return
    prefix = w[i - 1] if i and w[i - 1] in _DIRECT | _GEN else ""
    host = j - 1 if name else k
    if t[host].head == k and t[host].rel.startswith("nummod"):
        host = k
    case = _governor(t, w, i, host)
    if not case and i and w[i - 1] in {"зарплатой", "населением", "стоимостью"}:
        case = "acc"
    _, few, _, abbr = _SCALE[scale]
    if _NUMBER.fullmatch(word):
        if not abbr or name not in (few, abbr):
            return
        alternatives = [word + " " + (few if name == abbr else abbr)]
    else:
        if not n or not case:
            return
        gen, acc = case == "gen", case == "acc"
        full = _ending(n, scale, gen, acc)
        if name and name not in {full, abbr}:
            return
        alternatives = []
        # A digital subject can have neuter or plural agreement. Spelling
        # out a singular head may require a new predicate ("осталась").
        if n == 1 and case == "nom" and word.isdecimal():
            return
        if n == 1:
            if not gen:
                alternatives.append(full)
            if w[k] in _MONEY:
                alternatives.append(_one(scale, gen, acc) + " " + full)
        elif n > 1:
            if not name or not word.isdecimal() or name == abbr:
                alternatives.append(f"{n} {full}")
            if name == full and abbr and word.isdecimal():
                alternatives.append(f"{n} {abbr}")
            if n in _CARD and i not in done and (not name or word.isdecimal()):
                spelled = _spoken(n, gen, scale == 1000)
                alternatives.append(spelled + " " + full)
            if name and scale == 1000 and n < 10:
                alternatives.append(f"{n}000")
    start = i - bool(prefix)
    if i >= 2 and w[i - 2 : i] in _GOVERNED:
        start = i - 2
    for value in alternatives:
        yield _Option(start, k + 1, " ".join((*w[start:i], value, *w[j : k + 1])), "scale", 1.25)


def _regular(t, w, i, done):
    """Spell an isolated governed integer, excluding S154's proposals."""
    n = _small(w[i])
    if not n or n == 1 or not w[i].isdecimal() or i in done:
        return
    head = t[i].head
    if head not in (i + 1, i + 2) or not t[i].rel.startswith("nummod"):
        return
    if head == i + 2 and not (
        t[i + 1].pos == "ADJ"
        and t[i + 1].head == head
        and "Case=Gen" in t[i + 1].feats
        and "Number=Plur" in t[i + 1].feats
        and _CYR.fullmatch(t[i + 1].word)
    ):
        return
    noun = t[head]
    if n not in _CARD and not (20 < n < 100 and n % 10 >= 5 and noun.lemma in _TIME):
        return
    case = _governor(t, w, i, head)
    if not case or noun.lemma in _NOT_COUNT or not _CYR.fullmatch(noun.word):
        return
    gen = case == "gen"
    if n < 5 and not gen:
        if (
            "Case=Gen" not in noun.feats
            or "Number=Sing" not in noun.feats
            or noun.pos != "NOUN"
            or "Abbr=Yes" in noun.feats
            or len(noun.word) < 3
            or noun.word in _SHORT_UNIT
            or n == 2
            and "Gender=" not in noun.feats
            or "Animacy=Anim" in noun.feats
            and case == "acc"
            or noun.word in {"места", "класса", "ранга", "типа", "сорта", "марта"}
        ):
            return
    elif not _plural(t, head):
        return
    if any(z.head == head and z.rel in {"conj", "cc", "det"} for z in t):
        return
    replacement = _spoken(n, gen, "Gender=Fem" in noun.feats)
    start = i - bool(i and w[i - 1] in _GEN | _DIRECT)
    if i >= 2 and w[i - 2 : i] in _GOVERNED:
        start = i - 2
    yield _Option(
        start, head + 1, " ".join((*w[start:i], replacement, *w[i + 1 : head + 1])), "count", 1.35
    )


def _rank(t, w, i):
    if not i or not _DIGIT.fullmatch(w[i]) or w[i + 1] != "место":
        return
    n = int(w[i])
    if n >= len(_RANK) or t[i + 1].head < 0:
        return
    governor = t[t[i + 1].head]
    if (
        governor.lemma in {"занять", "занимать", "подняться", "выйти", "опуститься"}
        and t[i + 1].rel in {"obj", "obl"}
        and t[i].head == i + 1
    ):
        yield _Option(i, i + 2, _RANK[n] + " место", "rank", 1.1)


def _units(t, w, i):
    """Only explicit dimensions or distances, never rates, products or lists."""
    if not i or not _DIGIT.fullmatch(w[i]):
        return
    n = int(w[i])
    if w[i - 1] == "в" and w[i + 2 : i + 3] == ("от",):
        for unit in ("км", "м"):
            full = _metric_form(unit, n, True)
            if w[i + 1] in {unit, full}:
                other = full if w[i + 1] == unit else unit
                yield _Option(i - 1, i + 3, f"в {n} {other} от", "unit", 1.25)
    if w[i + 1] not in _METRIC:
        return
    if w[i + 1] == "кг":
        if t[i - 1].lemma != "весить":
            return
    elif w[i - 1] not in {"диаметром", "высотой", "шириной", "глубиной", "длиной", "радиусом"}:
        if i < 2 or w[i - 2 : i] != ("на", "высоту"):
            return
    yield _Option(i, i + 2, w[i] + " " + _metric_form(w[i + 1], n), "unit", 1.2)


def _calendar(t, w, i):
    v = w[i]
    if not i:
        return
    prev = w[i - 1]
    if _DECADE.fullmatch(v):
        suffix = w[i + 1]
        if suffix in {"гг", "г", "год", "годы", "годов", "годах"}:
            if suffix not in {"годы", "годов", "годах"}:
                return
            j = i + 2
        else:
            j = i + 1
        if j < len(t) and t[j].pos in {"NOUN", "NUM", "ADJ"}:
            return
        if j < len(t) and w[j] in {"до", "по", "и", "или", "–", "—", "-", "гг", "же", "годов"}:
            return
        if prev == "в" and (
            v.endswith("-х") and suffix == "годах" or v.endswith("-е") and suffix == "годы"
        ):
            alt = "е годы" if suffix == "годах" else "х годах"
            yield _Option(i, i + 2, v[:-1] + alt, "decade", 0.9)
            if j < len(t) and t[j].pos in {"VERB", "AUX", "PUNCT", "PRON", "ADV"}:
                yield _Option(i, i + 2, v, "decade", 1.15)
        elif prev in {
            "с",
            "до",
            "после",
            "начала",
            "начале",
            "конце",
            "конца",
            "середине",
            "середины",
        } and v.endswith("-х"):
            if suffix == "годов" and (j >= len(t) or t[j].pos != "PROPN"):
                yield _Option(i, i + 2, v, "decade")
            elif j == i + 1 and prev not in {"до", "с", "после"}:
                yield _Option(i, i + 1, v + " годов", "decade")
        return
    if not re.fullmatch(r"(?:1[0-9]{3}|20[0-9]{2})", v) or not _MONTH.fullmatch(prev):
        return
    if i < 2 or not (
        re.fullmatch(r"[1-9]|[12][0-9]|3[01]", w[i - 2])
        or w[i - 2] in {"с", "до", "конец", "начало", "середину"}
    ):
        return
    if t[i + 1].pos in {"ADP", "VERB", "AUX"} and w[i + 1] not in {"до", "по", "с", "к"}:
        yield _Option(i, i + 1, v + " года", "calendar", 0.8)


def _temporal(t, w, i):
    v = w[i]
    prev = w[i - 1] if i else ""
    if prev in {"только", "всего", "даже", "уже", "ещё", "еще", "лишь", "не", "ни", "по", "каждые"}:
        return
    pair = " ".join(w[i : i + 2])
    if w[i : i + 2] in _DURATIVE:
        j = i + 3 + (w[i + 2 : i + 3] == ("последних",))
        if j >= len(t) or not (short := _short_duration(" ".join(w[i : j + 1]))):
            return
        # "В течение" can also introduce a deadline. Require an overt,
        # durative imperfective predicate and leave complements untouched.
        head = t[i].head
        if head not in {i + 1, j} or t[head].rel != "obl" or t[head].head < 0:
            return
        verb = t[head].head
        if (
            t[verb].lemma not in _ONGOING
            or "Aspect=Imp" not in t[verb].feats
            or "VerbForm=Fin" not in t[verb].feats
            or t[j - 1].head != j
            or t[j].head != head
            and j != head
            or any(z.head == verb and (z.pos == "PART" or z.rel in {"xcomp", "ccomp"}) for z in t)
            or any(z.head == j and z.rel in {"conj", "acl", "nmod"} for z in t)
        ):
            return
        yield _Option(i, j + 1, short, "span", 1.15)
    if v in {"раз", "один"} and (not i or t[i - 1].pos in {"VERB", "AUX"}):
        j = i + (4 if v == "один" else 3)
        phrase = " ".join(w[i:j])
        for short, long in _PAIRS["once"].items():
            if phrase in {short, long} and t[j - 3].rel == "obl":
                yield _Option(i, j, short if phrase == long else long, "once")
    if pair in _PAIRS["half"] and prev in {"за", "на", "через", "спустя"}:
        if i + 2 < len(t) and t[i + 2].pos in {"VERB", "AUX", "PUNCT", "PRON", "ADP"}:
            yield _Option(i, i + 2, _PAIRS["half"][pair], "half", 1.15)
    if v == "в" and (key := " ".join(w[i : i + 3])) in _PAIRS["factor"]:
        if (
            i
            and t[i - 1].lemma
            in {
                "увеличиться",
                "вырасти",
                "возрасти",
                "снизиться",
                "сократиться",
                "уменьшиться",
            }
            or i + 3 < len(t)
            and w[i + 3] in {"больше", "меньше", "выше", "ниже"}
        ):
            yield _Option(i, i + 3, _PAIRS["factor"][key], "factor", 0.9)
    if v in _MEASURES:
        j = i + 1 + (w[i + 1] == "в")
        if (
            j + 1 < len(t)
            and _small(w[j])
            and t[j + 1].lemma in _MEASURES[v]
            and t[j].head == j + 1
            and _CYR.fullmatch(t[j + 1].word)
            and "Case=Gen" in t[j + 1].feats
        ):
            target = " " if j == i + 2 else " в "
            yield _Option(i, j + 2, v + target + " ".join(w[j : j + 2]), "measure")
    if v in {"спустя", "через"}:
        first = i + 1
        stop = first + 1
        if v == "через":
            # "Работал через день" describes a recurring schedule.
            h = t[first].head
            if (
                h < 0
                or t[first].rel != "obl"
                or t[h].pos != "VERB"
                or "Aspect=Perf" not in t[h].feats
                or "Tense=Past" not in t[h].feats
                or prev in _ELAPSED
                or w[first] == "день"
            ):
                return
        if w[first] in _ELAPSED:
            pass
        elif (
            v == "спустя"
            and stop < len(w)
            and (_small(w[first]) or w[first] == "несколько")
            and t[stop].lemma in _TIME - {"раз"}
            and "Case=Gen" in t[stop].feats
        ):
            stop += 1
        else:
            return
        if (
            stop >= len(t)
            or t[stop].pos in {"NOUN", "ADJ", "NUM"}
            or w[stop]
            in {
                "после",
                "до",
                "как",
                "со",
                "с",
                "и",
                "или",
                "либо",
                "назад",
            }
        ):
            return
        if not any(z.pos == "VERB" and "Tense=Past" in z.feats for z in t):
            return
        core = " ".join(w[first:stop])
        yield _Option(i, stop, core + " спустя", "elapsed")
        if v == "через":
            yield _Option(i, stop, "спустя " + core, "elapsed")
    elif v in _ELAPSED or (_small(v) and t[i + 1].lemma in _TIME - {"раз"}):
        j = i + 1 if v in _ELAPSED else i + 2
        if (
            j < len(t)
            and w[j] == "спустя"
            and (not i or t[i - 1].pos not in {"ADP", "NUM", "ADJ"})
            and any(z.pos == "VERB" and "Tense=Past" in z.feats for z in t)
        ):
            yield _Option(i, j + 1, "спустя " + " ".join(w[i:j]), "elapsed")
            if j == i + 1 and v != "день":
                yield _Option(i, j + 1, "через " + v, "elapsed")


def _isolated(t, w, i):
    """Avoid series, ranks, dates, currencies and constituent numbers."""
    if i:
        prior = w[i - 1]
        if (
            prior in {"и", "до"}
            and i >= 2
            and (_small(w[i - 2]) or w[i - 2].isdecimal())
            or _small(prior)
            or prior in _MULT
            or t[i - 1].pos in {"NUM", "PROPN", "SYM"}
            or re.search(r"[0-9A-Za-z]", prior)
            or prior
            in {
                "№",
                "номер",
                "модель",
                "серия",
                "код",
                "статья",
                "версия",
                "индекс",
                "плюс",
                "минус",
                "с",
                "либо",
                "или",
                "от",
                "по",
                "–",
                "—",
                "-",
                "/",
                ":",
                "+",
                "−",
                "×",
                "±",
                "=",
                ">",
                "<",
                "≈",
                "$",
                "€",
            }
        ):
            return False
    if i >= 2 and w[i - 1] in {",", "."} and w[i - 2].isdecimal():
        return False
    if i + 1 < len(w) and t[i + 1].pos == "PROPN":
        return False
    return True


def _options(t):
    from .meaning_forms import _counts

    w = tuple(n.word.lower() for n in t)
    done = {r.b - 1 for r in _counts(t, w)}
    for i, v in enumerate(w[:-1]):
        yield from _calendar(t, w, i)
        yield from _temporal(t, w, i)
        if not (_small(v) or _NUMBER.fullmatch(v) or _BARE.fullmatch(v) or v in _MULT):
            continue
        if not _isolated(t, w, i):
            continue
        if w[i + 1] == "000" or _BARE.fullmatch(v) or w[i + 1] in _MULT or v in _MULT:
            yield from _money_scale(t, w, i, done)
        else:
            yield from _regular(t, w, i, done)
            yield from _rank(t, w, i)
            yield from _units(t, w, i)


_TRIGGER = re.compile(
    r"\d|\b(?:спустя|через|в течение|на протяжении|полтор[аы]|раз|раза|миллион\w*|миллиард\w*|триллион\w*|"
    r"тысяч\w*|высотой|длиной|шириной|глубиной|продолжительностью|длительностью)\b",
    re.I,
)
_MAGNITUDE = re.compile(
    r"\b(?:млн|млрд|трлн|тыс|тысяч[аиу]?|(?:миллион|миллиард|триллион)(?:а|ов)?|"
    r"[1-9][0-9]{0,2} ?000)\b",
    re.I,
)
_DEC = re.compile(r"\b(?:1[0-9]{2}|20[0-9])0-(?:х|е)\b")
_DATES = re.compile(
    r"\b(?:[1-9][0-9]? )?(?:января|февраля|марта|апреля|мая|июня|июля|августа|"
    r"сентября|октября|ноября|декабря)(?: \d{4})?\b|\b\d{4}(?: год[ау]?|-[хе]|-м|-го)\b",
    re.I,
)
_SPELL = {"count", "rank", "scale", "unit"}


def _style(text, e, start, stop):
    """Keep homogeneous series intact, including across sentence breaks."""
    old = text[e.start : e.end]
    left, right = text[start : e.start], text[e.end : stop]
    side = left + " " + right
    tag = e.kind[7:]
    if tag == "decade":
        return not _DEC.search(side)
    if tag == "unit":
        return not _METRIC_DATA.search(side) and not re.search(
            r"[0-9×²³]", _DATES.sub("", left[-75:] + " " + right[:75])
        )
    if tag not in _SPELL:
        return True
    if tag == "scale" and _MAGNITUDE.search(side):
        return False
    if re.match(r"\s+[А-ЯЁA-Z]", right):
        return False
    unit = old.split()[-1]
    for m in re.finditer(r"\b(\w+)\s+" + re.escape(unit) + r"\b", side, re.I):
        if m[1].isdecimal() or _small(m[1].lower()) or m[1].lower() in _MULT:
            return False
    if re.search(r"\d", _DATES.sub("", left[-85:] + " " + right[:85])):
        return False
    return not (
        re.search(r"(?:[\d№±<>≈×%$€/=:–—+−-]|\d[.,])\s*$", left)
        or re.match(r"\s*(?:[\d№±<>≈×%$€/=+−-]|[–—]\s*\d)", right)
    )


def edits(text: str, folder: Path) -> list[Edit]:
    """Return original-offset choices. Only a writer may need the parser."""
    if not _TRIGGER.search(text) or not re.search("[а-яёА-ЯЁ]", text):
        return []
    parser = _load("ru", (Path(folder) / "parser").resolve())
    hidden, _ = _protected(text)
    result = []
    last = -10000
    used = Counter()
    budget = max(2, len(words(text)) // 170)
    count = 0
    for line in re.finditer(r"[^\n\r]+", text):
        if line[0].lstrip().startswith(("—", "–", "- ", "•", "*")):
            continue
        spelling = False
        for offset, s in sentences(line[0]):
            if not _TRIGGER.search(s) or len(s) > 1400 or re.search(r"[<>/@\\_`]", s):
                continue
            spans = tuple(_TOKEN.finditer(s))
            if not 3 <= len(spans) <= 120:
                continue
            off = line.start() + offset
            raw = tuple(m[0] for m in spans)
            t = parser.parse(raw)
            if not t:
                continue
            for z in _options(t):
                start, end = off + spans[z.a].start(), off + spans[z.b - 1].end()
                old = text[start:end]
                if old != " ".join(raw[z.a : z.b]) or any(hidden[start:end]):
                    continue
                new = z.new
                if not z.a and (old[0].isupper() or old[0].isdigit()):
                    new = new[0].upper() + new[1:]
                if (
                    old[0].isupper()
                    and z.a
                    or not z.a
                    and new[0].isdigit()
                    and old[0].isupper()
                    or any(n.word != n.word.lower() for n in t[z.a + 1 : z.b])
                ):
                    continue
                if (
                    start
                    and not text[start - 1].isspace()
                    or end < len(text)
                    and text[end] not in " \n\r.,;:!?…"
                ):
                    continue
                e = Edit(start, end, new, z.cost, "values-" + z.kind)
                if not equivalent(old, new, e.kind) or not _style(
                    text, e, line.start(), line.end()
                ):
                    continue
                if start != last:
                    if (
                        start - last < 300
                        or count >= budget
                        or used[z.kind] >= 2
                        or spelling
                        and z.kind in _SPELL
                    ):
                        continue
                    count += 1
                    used[z.kind] += 1
                    spelling |= z.kind in _SPELL
                    last = start
                result.append(e)
    return result
