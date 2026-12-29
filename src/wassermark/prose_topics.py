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


def _lemma(token, initial, morph):
    if (not _LETTERS.fullmatch(token.casefold()) or
            not (token.islower() or initial and token.istitle())):
        return None
    analyses = morph.parse(token)
    totals = Counter()
    ambiguous_name = False
    for p in analyses:
        if not p.is_known:
            continue
        if _PROPER & p.tag.grammemes:
            ambiguous_name |= p.score >= .1 or token.istitle()
            continue
        if p.tag.POS == 'NOUN' and _LETTERS.fullmatch(p.normal_form):
            totals[p.normal_form] += p.score
    if not totals or ambiguous_name:
        return None
    best, mass = min(totals.items(), key=lambda pair: (-pair[1], pair[0]))
    # About equal noun/verb or conflicting nominal analyses are unsafe to use.
    if mass < .60 or any(k != best and v >= .25 for k, v in totals.items()):
        return None
    return best


def _occurrences(text, *, generic=False):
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
        if (not adjacent_title and len(token) >= 3 and
                (token.islower() or initial) and _LETTERS.fullmatch(token.casefold())):
            key = token, initial
            if key not in local:
                local[key] = _lemma(token, initial, _morph())
            lemma = local[key]
            if lemma and (generic or _fold(lemma) not in _GENERIC):
                yield position, sentence, lemma, bool(_ADJ.fullmatch(prev))
        prev, initial = token.lower(), False


def topics(text: str) -> list[str]:
    """Return at most 64 common-noun dictionary forms; merge ё/е variants.

    Rank by frequency, dispersion, nearby nouns and descriptive context.
    Ties are public. Morphological disambiguation is approximate.
    """
    seen = defaultdict(list)
    forms = {}
    links = defaultdict(set)
    window = []
    for pos, sentence, lemma, desc in _occurrences(text):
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
