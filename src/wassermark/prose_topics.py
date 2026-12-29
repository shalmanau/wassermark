"""Public Russian topic inventory for an optional explicit keyword appendix.

Run this on the body, excluding the appendix itself. No input text or extracted
word is recorded. Do not equate topic count with verified payload capacity.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from functools import lru_cache
import math
import re
import unicodedata


# Brief editorial stop list. Closed grammatical classes are excluded by POS.
_GENERIC = frozenset("""
год день неделя месяц век время пора час минута секунда утро вечер дата раз
начало конец середина момент период срок часть место случай сторона число
количество ряд пара половина процент тысяча миллион миллиард мера степень
вид тип способ образ пример вопрос ответ дело факт результат ситуация
причина основа отношение условие ход возможность необходимость этап уровень
слово имя название заголовок значение внимание очередь точка порядок
человек жизнь работа дело мир страна город район область группа
""".split())
_PROPER = frozenset(("Name", "Surn", "Patr", "Geox", "Orgn", "Trad", "Abbr", "Infr"))
# Upper-case abbreviations, compounds, digits, URLs and direct quotations
# cannot be split into apparently eligible little words.
_HIDE = re.compile(
    r'(?mis)\x60{3}.*?(?:\x60{3}|\Z)|\x60[^\x60\n]*\x60|«[^»]*»|“[^”]*”|„[^“]*“|"[^"\n]*"'
    r'|https?://\S+|www\.\S+|\S+@\S+|\[[^\]\n]+\]\([^)]*\)'
)
_TOKEN = re.compile(r"[\w\u0301'’\-‐‑]+|[.!?…\n]+")
_LETTERS = re.compile(r"[а-яё]{3,48}")
_BOUNDARY = frozenset(".!?…\n")
_ADJ = re.compile(r"[а-яё]+(?:ый|ой|ая|ые|ие|яя|ое|ее|ий|ого|его|ому|ему|ую|юю|ом|ем|ыми|ими|ых|их)$")


@lru_cache(maxsize=1)
def _morph():
    import pymorphy3

    return pymorphy3.MorphAnalyzer(lang="ru")


def _fold(word):
    return word.replace("ё", "е")


# Common grammatical readings of a nominal-looking word, not free topics.
# The same surface word in other positions remains eligible.
_FUNCTION = frozenset("""
в_качестве в_связи в_виде в_течение в_продолжение в_отличие в_пределах
в_отношении в_соответствии в_рамках в_силу в_честь в_пользу в_результате
в_составе в_ходе в_конце в_заключение в_начале в_целях в_процессе
за_счет за_исключением за_пределами при_помощи с_помощью по_поводу
по_мере по_данным по_словам по_мнению по_причине по_сравнению на_фоне
на_основе на_основании на_протяжении на_счет на_месте со_стороны
под_видом под_руководством под_названием с_целью с_учетом с_точки
""".split())


def _lemma(token, initial, morph, *, legacy=False):
    if (not _LETTERS.fullmatch(token.casefold()) or
            not (token.islower() or initial and token.istitle())):
        return None
    analyses = morph.parse(token)
    totals = Counter()
    ambiguous_name = False
    modifier = 0.
    for p in analyses:
        if not p.is_known:
            continue
        if _PROPER & p.tag.grammemes:
            ambiguous_name |= p.score >= .1 or token.istitle()
            continue
        if p.tag.POS == 'NOUN' and _LETTERS.fullmatch(p.normal_form):
            totals[p.normal_form] += p.score
        if p.tag.POS in ('ADJF', 'ADJS', 'PRTF', 'PRTS', 'NPRO', 'PREP'):
            modifier += p.score
    if not totals or ambiguous_name:
        return None
    best, mass = min(totals.items(), key=lambda pair: (-pair[1], pair[0]))
    if not legacy and (modifier >= .1 or mass < .75):
        return None
    rival = .25 if legacy else .05
    if mass < .60 or any(k != best and v >= rival for k, v in totals.items()):
        return None
    return best


def _occurrences(text, *, generic=False, legacy=False):
    """Yield (position, sentence, lemma, adjective cue) in original order."""
    if not isinstance(text, str):
        raise TypeError("Ожидается строка")
    body = _HIDE.sub(" ", unicodedata.normalize("NFKC", text))
    sentence = position = 0
    prev, initial, local = "", True, {}
    tokens = list(_TOKEN.finditer(body))
    for i, match in enumerate(tokens):
        token = match.group()
        if token[0] in _BOUNDARY:
            sentence += 1
            prev, initial = "", True
            continue
        position += 1
        after = tokens[i+1].group() if i+1 < len(tokens) else ""
        adjacent_title = token.istitle() and after[:1].isupper()
        functional = (not legacy and _fold(prev + "_" + token.lower()) in _FUNCTION)
        if (not adjacent_title and not functional and len(token) >= 3 and
                (token.islower() or initial) and _LETTERS.fullmatch(token.casefold())):
            key = token, initial
            if key not in local:
                local[key] = _lemma(token, initial, _morph(), legacy=legacy)
            lemma = local[key]
            if lemma and (generic or _fold(lemma) not in _GENERIC):
                yield position, sentence, lemma, bool(_ADJ.fullmatch(prev))
        prev, initial = token.lower(), False


def topics(text: str, *, legacy: bool = False) -> list[str]:
    """Return at most 64 common-noun dictionary forms; merge ё/е variants.

    Rank by frequency, dispersion, nearby nouns and descriptive context.
    Ties are public. Morphological disambiguation is approximate.
    legacy=True is for the original research controls only.
    """
    seen = defaultdict(list)
    forms = {}
    links = defaultdict(set)
    window = []
    for pos, sentence, lemma, desc in _occurrences(text, legacy=legacy):
        k = _fold(lemma)
        if k not in forms or "ё" in lemma:
            forms[k] = lemma
        seen[k].append((pos, sentence, desc))
        window = [(p, s, w) for p, s, w in window if s == sentence and pos-p <= 4]
        for _, _, w in window:
            if k != w:
                links[k].add(w)
                links[w].add(k)
        window.append((pos, sentence, k))

    def rank(k):
        rows = seen[k]
        weight = (2 * math.log2(len(rows)) + math.log2(len({s for _, s, _ in rows}))
                  + .5 * math.log2(1 + len(links[k]))
                  + .35 * any(d for _, _, d in rows) + .04 * min(12, len(k)))
        return -weight, rows[0][0], k

    return [forms[k] for k in sorted(seen, key=rank)[:64]]
