"""Russian constituent transpositions, selected independently of the payload.

Dates are recognized before ordering whole constituents. In particular UD
parsers sometimes attach a calendar frame to an adjacent name. In coordination
only the slot order changes, never the conjunction or punctuation pattern.
"""

from __future__ import annotations

from collections import Counter
from itertools import permutations
from pathlib import Path
import re

from .meaning_constructions import _frozen
from .meaning_editor import local_edit, sentences
from .meaning_mentions import _protected
from .meaning_linearize import _isolates, _complex, _feat, _rel, _topology, _windows
from .meaning_syntax import _TOKEN, _load, _spell, _changed
from .meaning_text import Edit, words


_RUS = re.compile("[а-яёА-ЯЁ]")
_SKIP = re.compile(r"[<>@\\_\t\r\n]|^[-—–]")
_SCOPE = re.compile(
    r"(?i)(?:не|ни|ли|только|даже|именно|лишь|так|вместо|между|поочер[её]дно|"
    r"соответственно|почему|зачем|кто|что|где|когда|котор\w*|чей|пока|как|"
    r"ещ[её]|однако|поскольку|куда|откуда|более|менее|около|почти|уже|всего)"
)
_MONTHS = frozenset(
    "январь февраль март апрель май июнь июль август сентябрь октябрь ноябрь декабрь".split()
)
_SEASONS = frozenset("весна зима осень лето".split())
_TIME_P = frozenset("в во с со на к после до за перед от".split())
_TIME_YEAR = frozenset("год век столетие сезон".split())
_TIME_ADJ = frozenset(
    "следующий текущий этот тот последний прошлый предыдущий весь ближайший новый будущий".split()
)
_TIME_NOUN = _TIME_YEAR | frozenset("месяц день момент время утро вечер ночь неделя".split())
_TIME_E = frozenset(
    "затем впоследствии также позднее иногда впредь изначально ранее вскоре тогда первоначально потом обычно "
    "однажды теперь сейчас недавно позже там здесь зимой летом весной осенью".split()
)
_AUX = frozenset("и а но однако когда где что затем".split())
_YEAR = re.compile(r"(?:[12][0-9]{3}(?:-е|-х|-м|-го)?|[XIV]+)")
_PFX = frozenset(
    "начала конца середины начале конце середине началу концу середину половине половины".split()
)
_COORD_RISK = re.compile(
    r"(?i)\b(?:соответственно|сначала|затем|хронологически|последовательно|позже|между|поочер[ёе]дно|"
    r"последн\w*|первы\w*|перво\w*|второ\w*|треть\w*|ранн\w*|поздн\w*|порядк(?!а \d)\w*|"
    r"далее|оба|обе|наконец|потом|именно|(?<!\bи )(?:другие|иные)|впоследствии|либо|названи\w*|"
    r"наименован\w*|маршрут\w*|департамент\w*|министерств\w*)\b"
)
_LINKER = {"и", "или", ","}


def _calendar(t, i):
    """Exclusive end of an isolated calendar expression, in token indices."""
    n = len(t)
    w = t[i].word.casefold()
    j = i + int(w in _TIME_P)
    if j >= n:
        return None
    day = t[j].word.isdecimal() and len(t[j].word) <= 2 and 1 <= int(t[j].word) <= 31
    dated = False
    if day:
        j += 1
        if not (j < n and t[j].lemma in _MONTHS):
            return None
        j += 1
        dated = True
    elif (t[j].lemma in _MONTHS and i != j) or t[j].lemma in _SEASONS:
        j += 1
        dated = True
    elif j > i:
        if t[j].lemma in _TIME_ADJ and j + 1 < n:
            k = j + 1 + int(t[j + 1].word == "же")
            if (
                k < n
                and t[k].lemma in _TIME_NOUN
                and not (
                    k + 1 < n
                    and (
                        _YEAR.fullmatch(t[k + 1].word)
                        or t[k + 1].word.lower() in ("–", "—", "-", "по", "до", "спустя", "назад")
                    )
                )
            ):
                return k + 1, "short"
            if k + 1 < n and _YEAR.fullmatch(t[k].word) and t[k + 1].lemma in _TIME_YEAR:
                return k + 2, "date"
        if j + 1 < n and t[j].lemma in ("первый", "второй") and t[j + 1].lemma == "половина":
            j += 1
        if t[j].word.lower() in _PFX:
            j += 1
            if j < n and t[j].lemma in _MONTHS:
                j += 1
                dated = True
    if j < n and _YEAR.fullmatch(t[j].word) and (dated or w in _TIME_P):
        j += 1
        if j < n and t[j].lemma in _TIME_YEAR:
            j += 1
        elif w not in _TIME_P or t[j - 1].word[-1:] not in ("м", "е", "х", "о"):
            return None
        dated = True
    if dated and not (j < n and t[j].word.lower() in ("–", "—", "-", "по", "до", "спустя", "назад")):
        return j, "date"
    return None


def _left(t, i):
    return (
        not i
        or t[i - 1].word in (",", ":", ";")
        or (t[i - 1].word.lower() in _AUX and (i == 1 or t[i - 2].word in (",", ";")))
    )


def _slot(t, a, b, c):
    """Exchange adjacent half-open intervals [a,b) and [b,c)."""
    ids = tuple(range(len(t)))
    return ids[:a] + ids[b:c] + ids[a:b] + ids[c:]


def _phrase(t, a, b):
    return b - a <= 12 and all(
        x.pos not in ("PUNCT", "SYM", "PART", "CCONJ", "SCONJ", "AUX")
        and "VerbForm=Fin" not in x.feats
        and not _SCOPE.fullmatch(x.word)
        for x in t[a:b]
    )


def _subject(t, a, b):
    return (
        a < b
        and _phrase(t, a, b)
        and t[a].pos in ("PRON", "NOUN", "PROPN", "ADJ", "DET")
        and all(x.pos != "ADP" for x in t[a:b])
    )


def _agrees(t, fan, h, k):
    """A guessed subject cannot silently change case or violate agreement."""
    u = t[k]
    if u.pos not in ("NOUN", "PRON", "PROPN") or "Case=Nom" not in u.feats:
        return False
    if _SCOPE.fullmatch(u.word) or any(t[i].rel == "conj" for i in fan[k]):
        return False
    predicate = next((t[i] for i in fan[h] if _rel(t[i]) in ("aux", "cop")), t[h])
    return all(
        not _feat(u, f) or not _feat(predicate, f) or _feat(u, f) == _feat(predicate, f)
        for f in ("Number", "Gender")
    )


def _subjects(t, fan, windows):
    """Move a complete nominative subject across a fronted circumstance."""
    for h, row in windows:
        if t[h].pos not in ("VERB", "AUX", "ADJ", "NOUN"):
            continue
        row = _complex(t, row)
        for index, g in enumerate(row):
            a, b, u = g.start, g.stop, g.root
            if (
                g.role != "nsubj"
                or g.size > 10
                or b > h
                or h - b > 5
                or not _agrees(t, fan, h, u)
                or any(x.pos not in ("AUX", "PART", "ADV", "ADP", "DET") for x in t[b:h])
            ):
                continue
            # The analyzer may treat a date as a noun modifier or fragment it
            # into day, month and year. Only a complete calendar can be detached.
            for i in range(max(a - 9, 0), min(u + 1, a + 9)):
                if not _left(t, i):
                    continue
                cal = _calendar(t, i)
                if not cal and t[i].word.casefold() in _TIME_E:
                    cal = i + 1, "adv"
                if not cal or not a <= cal[0] <= u:
                    continue
                j, kind = cal
                if _subject(t, j, b) and any(
                    x.pos in ("VERB", "AUX") or _rel(x) == "cop" for x in t[b : h + 1]
                ):
                    yield _slot(t, i, j, b), "time-subject-" + kind, 0.85 if kind == "date" else 1.05
            if _left(t, a) and _subject(t, a, b) and b < h:
                # The reverse operation must not front a relative pronoun.
                if (
                    t[b].word.lower() in _TIME_E
                    and t[b].head == h
                    and t[b].pos in ("ADV", "PART")
                    and t[b + 1].word.lower() not in ("как", "же", "ли")
                    and not _SCOPE.fullmatch(t[a].word)
                    and t[a].pos in ("PRON", "PROPN", "NOUN")
                ):
                    yield _slot(t, a, b, b + 1), "post-adv", 1.3
                if (cal := _calendar(t, b)) and cal[0] <= h and t[b].word.lower() in _TIME_P:
                    yield _slot(t, a, b, cal[0]), "post-calendar", 1.15
            if not index or not _subject(t, a, b):
                continue
            prev = row[index - 1]
            i, j = prev.start, prev.stop
            if (
                prev.role not in ("advmod", "obl")
                or not _left(t, i)
                or not _phrase(t, i, j)
                or not 2 <= j - i <= 6
                or t[i].word.lower()
                not in (
                    "в",
                    "во",
                    "при",
                    "с",
                    "после",
                    "к",
                    "за",
                    "до",
                    "по",
                    "на",
                    "через",
                    "перед",
                    "для",
                )
                or t[j - 1].pos in ("ADP", "DET", "ADJ")
                or t[h].pos != "VERB"
            ):
                continue
            if t[j - 1].pos == "PROPN" and t[j - 1].rel == "nmod" and t[j].word[0].islower():
                continue
            if any(_feat(x, "Case") == "Nom" and x.pos == "PROPN" for x in t[i:j]):
                continue
            if any(x.pos == "ADP" and x.word.lower() in ("в", "во") for x in t[i + 1 : j]):
                continue
            if t[i].word.lower() == "на" and u == a and t[u].pos == "NOUN" and j - i == 2:
                continue
            yield _slot(t, i, j, b), "frame-subject", 1.5


def _vbound(t, fan, h):
    aux = [k for k in fan[h] if t[k].rel in ("cop", "aux", "aux:pass")]
    if len(aux) > 1 or (aux and aux[0] + 1 != h) or t[h].pos != "VERB":
        return None
    if not aux and not ("VerbForm=Fin" in t[h].feats or "Variant=Short" in t[h].feats):
        return None
    return aux[0] if aux else h, h + 1


def _verb_dates(t, fan, spans):
    """Dates can also trail the finite predicate, but never split a name."""
    for h, u in enumerate(t):
        if not (v := _vbound(t, fan, h)):
            continue
        a, b = v
        if any(t[k].word.lower() in ("не", "ни", "ли", "лишь", "только", "еле") for k in fan[h]):
            continue
        m = next((k for k in fan[h] if _rel(t[k]) == "nsubj" and spans[k]), None)
        sub = spans[m] if m is not None else None
        obj = next((k for k in fan[h] if _rel(t[k]) == "obj" and spans[k] and spans[k][0] == b), None)
        for i in range(max(0, a - 12), a):
            if not _left(t, i) or not (cal := _calendar(t, i)):
                continue
            j, kind = cal
            if j > a:
                continue
            if (j == a and m is None) or (sub == (j, a) and _subject(t, j, a) and _agrees(t, fan, h, m)):
                if (
                    kind == "date"
                    and u.lemma not in ("стать", "начать", "принимать")
                    and (b >= len(t) or t[b].pos not in ("PRON", "VERB", "AUX"))
                    and (
                        m is not None
                        or ("Voice=Pass" in u.feats and b < len(t) and t[b].pos in ("ADP", "NOUN"))
                        or (
                            b < len(t)
                            and t[b].pos == "ADP"
                            and "Tense=Past" in u.feats
                            and u.rel == "root"
                            and any(
                                _rel(t[k]) == "obl"
                                and _feat(t[k], "Case") == "Loc"
                                and spans[k]
                                and spans[k][0] == b
                                for k in fan[h]
                            )
                        )
                    )
                ):
                    yield _slot(t, i, j, b), "time-postverb", 1.65
                if (
                    obj is not None
                    and _phrase(t, b, spans[obj][1])
                    and not any(x.pos in ("VERB", "AUX", "ADP") for x in t[b : spans[obj][1]])
                ):
                    edge = spans[obj][1]
                    if edge == len(t) or t[edge].word in (".", ";", "!"):
                        yield _slot(t, i, j, edge), "time-final", 1.35
            if (
                j < a
                and t[j].pos == "ADP"
                and t[j].word.lower() in ("в", "на", "по", "за", "под", "у", "из", "для")
                and _phrase(t, j, a)
                and any(spans[k] == (j, a) and _rel(t[k]) == "obl" for k in fan[h])
            ):
                yield _slot(t, i, j, a), "time-place", 1.05
        if b >= len(t) or not (cal := _calendar(t, b)):
            continue
        j, kind = cal
        if j < len(t) and t[j].word.lower() in ("в", "на"):
            for k in fan[h]:
                if (
                    _rel(t[k]) == "obl"
                    and spans[k]
                    and spans[k][0] == j
                    and _feat(t[k], "Case") == "Loc"
                ):
                    end = spans[k][1]
                    if end - j <= 5 and _phrase(t, j, end) and (end == len(t) or t[end].pos == "PUNCT"):
                        yield _slot(t, b, j, end), "date-location", 1.3
        if j < len(t) and t[j].word not in (".", ";", "!"):
            continue
        if (
            m is not None
            and sub[1] == a
            and _left(t, sub[0])
            and _subject(t, sub[0], a)
            and _agrees(t, fan, h, m)
            and t[sub[0]].pos in ("PRON", "PROPN", "DET")
        ):
            yield _slot(t, sub[0], b, j), "date-before-subject", 1.25
        if _left(t, a) and m is None and (u.pos == "VERB" or t[a].pos == "AUX"):
            yield _slot(t, a, b, j), "date-before-verb", 1.25


def _tokpos(u):
    if re.fullmatch(r"[a-zA-Z]+", u.word) and u.word[:1].isupper():
        return "LAT"
    return u.pos


def _concord(modifier, head):
    """A plural adjective on a singular head may govern the whole list."""
    number = _feat(head, "Number")
    return (
        modifier.rel == "amod"
        and number in {"Sing", "Plur"}
        and number == _feat(modifier, "Number")
        and _feat(head, "Case") == _feat(modifier, "Case")
        and (number == "Plur" or _feat(head, "Gender") == _feat(modifier, "Gender"))
    )


def _nominal_ranges(t, a):
    """Keep a repeated preposition with the same complement at every slot."""
    yield from _nominal_parts(t, a)
    if t[a].pos == "ADP" and t[a].word.casefold() in {"в", "на", "при", "для", "с", "по", "о", "из"}:
        for _, b, h in _nominal_parts(t, a + 1):
            if t[a].head == h and t[h].pos == "NOUN":
                yield a, b, h


def _nominal_parts(t, a):
    """A name, a head with adjectives, or a head with its own genitive."""
    if a >= len(t) or not t[a].word.isalpha() or len(t[a].word) < 2:
        return
    if _tokpos(t[a]) in {"LAT", "PROPN", "NOUN", "ADJ"}:
        yield a, a + 1, a
    if a + 1 >= len(t) or not t[a + 1].word.isalpha() or len(t[a + 1].word) < 2:
        return
    if (_tokpos(t[a]), _tokpos(t[a + 1])) in {("PROPN", "PROPN"), ("LAT", "LAT")}:
        yield a, a + 2, a + 1 if t[a].head == a + 1 else a
    for h in range(a + 1, min(a + 3, len(t))):
        if t[h].pos != "NOUN" or not t[h].word.isalpha():
            continue
        if not all(x.pos == "ADJ" and x.head == h and _concord(x, t[h]) for x in t[a + 1 : h]):
            continue
        if t[a].pos == "ADJ" and t[a].head == h and _concord(t[a], t[h]):
            yield a, h + 1, h
        # A chain of genitives has ambiguous attachment. Only admit an
        # explicit complement when the other member has one as well.
        if (
            t[a].pos == "NOUN"
            and _feat(t[a], "Case") != "Gen"
            and t[h].rel in {"nmod", "compound"}
            and t[h].head == a
            and _feat(t[h], "Case") == "Gen"
        ):
            yield a, h + 1, a


def _noun_parallel(t, prev, nxt):
    a, b, x = prev
    c, e, y = nxt
    if (x + 1 < b) != (y + 1 < e):
        return False
    if any(_feat(t[k], "Animacy") == "Anim" for k in (x, y)):
        return (
            all(_feat(t[k], "Animacy") == "Anim" and _feat(t[k], "Number") == "Plur" for k in (x, y))
            and b - a == e - c
        )
    if t[b].word == "," or b - a == e - c or t[a].pos == "ADP" or x + 1 < b:
        return True
    # In a short pair a leading adjective can apply to both nouns. A
    # trailing adjective may move first only if it cannot agree with both.
    if b - a > 1:
        return False
    if _feat(t[x], "Number") != _feat(t[y], "Number"):
        return True
    return _feat(t[x], "Number") == "Sing" and (
        (_feat(t[x], "Gender") == "Fem") != (_feat(t[y], "Gender") == "Fem")
    )


def _content(t, fan, a, b):
    return not any(
        _rel(t[k]) not in {"cc", "conj", "case", "punct"}
        for j in range(a, b)
        for k in fan[j]
        if not a <= k < b
    )


def _coordinate_compatible(t, fan, prev, nxt):
    a, b, x = prev
    c, e, y = nxt
    if c != b + 1 or t[b].word.lower() not in _LINKER:
        return False
    mode = _tokpos(t[x])
    if mode != _tokpos(t[y]):
        return False
    if t[a].pos == "ADP" or t[c].pos == "ADP":
        if t[a].pos != t[c].pos or t[a].word.casefold() != t[c].word.casefold():
            return False
    if mode == "ADJ" and t[x].feats != t[y].feats:
        return False
    if mode in {"PROPN", "NOUN", "ADJ"}:
        if not _feat(t[x], "Case") or _feat(t[x], "Case") != _feat(t[y], "Case"):
            return False
        if mode != "NOUN" and _feat(t[x], "Number") != _feat(t[y], "Number"):
            return False
        if not (
            t[y].rel == "conj" and (t[y].head == x or (t[x].rel == "conj" and t[y].head == t[x].head))
        ):
            return False
    if mode in {"NOUN", "ADJ"} and not all(j == 0 or t[j].word[0].islower() for j in (a, c)):
        return False
    if any(
        (
            t[k].lemma in _TIME_NOUN | _MONTHS | _SEASONS
            or _SCOPE.fullmatch(t[k].word)
            or t[k].lemma in ("другой", "иной", "прочий")
        )
        for k in (*range(a, b), *range(c, e))
    ):
        return False
    if mode != "LAT" and not (_content(t, fan, a, b) and _content(t, fan, c, e)):
        return False
    if mode == "PROPN" and b - a != e - c:
        return False
    return mode != "NOUN" or _noun_parallel(t, prev, nxt)


# Superlatives or an implied scale can order a list without explicit ranks.
_RANKED_LIST = re.compile(
    r"(?i)\b(?:наиболее|наименее|сам(?:ый|ой|ая|ого|ому|ыми?|ое|ую|ые|ых)|"
    r"\w+(?:ейш|айш)\w*|лучш\w*|худш\w*|рейтинг\w*|рекорд\w*|лидер\w*|"
    r"зан\w+ мест[аое]|топ|убыван\w*|возрастан\w*|алфавит\w*|"
    r"по (?:числ\w*|количеств\w*|объ[её]м\w*|дол[еям]\w*|площади|высоте|размер\w*))\b"
)
_NAME_ORDER = re.compile(
    r"(?i)\b(?:основные|ведущие|побыва\w*|посет\w*|проезжа\w*|маршрут\w*|объеха\w*)\b"
)
_ORDERED_WORD = re.compile(
    r"(?:первый|второй|третий|четв[её]ртый|пятый|шестой|седьмой|восьмой|девятый|"
    r"\w*(?:десятый|надцатый|дцатый|сотый|тысячный)|сороковой|девяностый|"
    r"(?:одно|двух?|тр[её]х|четыр[её]х|пяти)мерный)"
)
# Protect ratios, formal names and ordered stages of processes.
_FIXED_HEADS = frozenset(
    "разность отношение соотношение деление переход последовательность этап порядок "
    "совет нацсовет съезд академия министерство министр институт комиссия комитет "
    "центр отделение департамент управление университет факультет музей кафедра".split()
)
_STAGES = frozenset(
    "планирование разработка проектирование подготовка строительство испытание производство "
    "создание изготовление выпуск поставка продажа сборка монтаж закупка роспуск разоружение "
    "поступление окончание регистрация отправка получение запуск ввод вывод исследование".split()
)
_ORDERED_SCALES = tuple(
    frozenset(group.split())
    for group in (
        "малый мелкий средний крупный большой",
        "нижний средний верхний",
        "наружный внутренний внешний",
        "младший средний старший",
        "мужской женский женской средний",
        "древний современный старый новый",
        "ближний дальний",
        "восточный западный южный северный центральный",
        "правый левый",
        "первичный вторичный",
    )
)


def _coord_ordered(t, row, mode):
    a, b = row[0][0], row[-1][1]
    if mode in {"ADJ", "NOUN"}:
        for x in reversed(t[max(0, a - 5) : a]):
            if x.pos in ("PUNCT", "VERB", "AUX"):
                break
            if x.lemma in _FIXED_HEADS:
                return True
        if any(x.lemma.startswith("падеж") for x in t[max(0, a - 3) : b + 1]):
            return True
    heads = {t[j].lemma for _, _, j in row}
    if any(_ORDERED_WORD.fullmatch(v) for v in heads):
        return True
    if len(heads & _STAGES) > 1 or any(len(heads & scale) > 1 for scale in _ORDERED_SCALES):
        return True
    if (
        mode == "NOUN"
        and a
        and t[a - 1].pos == "ADP"
        and any(w.endswith("ние") for w in heads)
        and any(w.endswith("ка") for w in heads)
    ):
        return True
    # Reordering one copy of a repeated parallel construction hinders comparison.
    if len(heads & {x.lemma for x in (*t[:a], *t[b:])}) >= 2:
        return True
    low = max((i + 1 for i in range(a) if t[i].word == ";"), default=0)
    high = next((i for i in range(b, len(t)) if t[i].word == ";"), len(t))
    section = " ".join(x.word for x in t[low:high])
    return _RANKED_LIST.search(section) or mode in {"PROPN", "LAT"} and _NAME_ORDER.search(section)


def _plural_head(t, i):
    """UD may copy a shared adjective's number onto a singular first noun."""
    if _feat(t[i], "Number") != "Plur":
        return False
    from .meaning_syntax import _morphology

    try:
        parses = _morphology().parse(t[i].word)
    except (ImportError, RuntimeError):
        return False
    return any(p.is_known and {"NOUN", "plur"} <= p.tag.grammemes for p in parses)


def _coord_noun_edges(t, row):
    a, _, h = row[0]
    b = row[-1][1]
    if a:
        left = t[a - 1]
        case = _feat(t[h], "Case")
        if left.pos in ("DET", "NUM") or (
            left.pos in ("ADJ", "PRON", "PROPN", "VERB") and _feat(left, "Case") == case
        ):
            return False
        # A genitive after a conjunct may actually join an outer list,
        # even if the parse joins two inner genitives.
        if left.pos == "NOUN" and (case != "Gen" or left.rel == "conj"):
            return False
        if (
            a >= 2
            and left.pos != "ADP"
            and (
                t[a - 2].word in {"-", "–", "—"}
                or t[a - 2].pos == "NUM"
                or any(c.isdigit() for c in left.word)
            )
        ):
            return False
        if (
            a > 2
            and left.word == ","
            and t[a - 2].pos == "NOUN"
            and t[a - 3].pos == "ADJ"
            and (
                not _concord(t[a - 3], t[a - 2])
                or _feat(t[a - 3], "Number") == "Plur"
                and not _plural_head(t, a - 2)
            )
        ):
            return False
    if t[b].pos in ("ADP", "PROPN", "ADJ", "NUM", "NOUN") or "VerbForm=Inf" in t[b].feats:
        return False
    if (
        t[b].word == ","
        and b + 1 < len(t)
        and t[b + 1].word in {"на", "из", "для", "с", "у"}
        and t[a].pos != "ADP"
    ):
        return False
    for i, _, noun in row:
        if i < noun and t[i].pos == "ADP":
            i += 1
        if i < noun and (
            t[i].lemma in {"разный", "различный", "весь"}
            or _feat(t[i], "Number") == "Plur"
            and not _plural_head(t, noun)
        ):
            return False
    return len(row) == 2 or not any(_feat(t[i], "Animacy") == "Anim" for _, _, i in row)


def _coord_safe(t, row):
    """A maximal run of parse siblings can still cut a pair or a name."""
    a, _, h = row[0]
    b = row[-1][1]
    mode = _tokpos(t[h])
    if t[-1].word not in (".", "!", "?", "…") or b == len(t):
        return False
    if a and t[a - 1].word.casefold() in {"и", "или", "либо", "ни"}:
        return False
    if t[b].word in {"(", "[", "«", ":", "“"}:
        return False
    if (
        b + 1 < len(t)
        and t[b].word == ","
        and (t[b + 1].lemma in {"включая", "например", "особенно"} or "VerbForm=Part" in t[b + 1].feats)
    ):
        return False
    if (
        a > 1
        and t[a - 1].word == ","
        and (
            t[a - 2].word == ","
            or t[a - 2].pos in ("ADJ", "DET")
            and mode != "PROPN"
            or "VerbForm=Part" in t[a - 2].feats
        )
    ):
        return False
    if mode in {"PROPN", "LAT"}:
        if a and t[a - 1].word[:1].isupper() and t[a - 1].pos in ("PROPN", "ADJ", "X"):
            return False
        if t[b].word[:1].isupper() or t[b].pos == "NUM":
            return False
        # A country or territory can itself contain a conjunction.
        if (
            _feat(t[h], "Case") == "Gen"
            and t[row[-2][1]].word == "и"
            and any(
                x.lemma in ("из", "страна", "государство", "республика", "команда")
                for x in t[max(a - 4, 0) : a]
            )
        ):
            return False
        if any(re.fullmatch(r"\d+:\d+", v.word) for v in t):
            return False
    if mode == "ADJ" and t[b].pos == "PROPN":
        return False
    if mode == "NOUN" and not _coord_noun_edges(t, row):
        return False
    parent = t[h].head
    if _rel(t[h]) == "nsubj" and parent >= 0 and _feat(t[parent], "Number") == "Sing":
        return False
    if len({tuple(x.word for x in t[i:j]) for i, j, _ in row}) < len(row):
        return False
    return not _coord_ordered(t, row, mode)


def _coord_seqs(t, fan):
    """Find maximal homogeneous runs. Avoid linked ranks, dates and titles."""
    if _COORD_RISK.search(" ".join(x.word for x in t)):
        return
    all_chunks = [tuple(_nominal_ranges(t, i)) for i in range(len(t))] + [(), ()]
    groups = []
    for chunks in all_chunks[:-2]:
        for seg in chunks:
            queue = [(seg,)]
            while queue:
                seq = queue.pop()
                a, b, h = seq[-1]
                exts = [r for r in all_chunks[b + 1] if _coordinate_compatible(t, fan, seq[-1], r)]
                if exts and len(seq) < 6:
                    queue.extend(seq + (r,) for r in exts)
                    continue
                if len(seq) < 2:
                    continue
                first = seq[0][0]
                links = [t[s[1]].word for s in seq[:-1]]
                if not first and (b == len(t) or t[b].word == ".") or any(w != "," for w in links[:-1]):
                    continue
                if len(seq) == 2 and links[0] == ",":
                    if not (
                        (first and t[first - 1].word == ",") or (b < len(t) and t[b].word in _LINKER)
                    ):
                        continue
                    if not first or any(
                        x.pos == "VERB" and "VerbForm=Part" in x.feats for x in t[first:b]
                    ):
                        continue
                if _tokpos(t[h]) == "LAT" and len(seq) < 3:
                    continue
                if (
                    first
                    and t[first - 1].word == "."
                    or b < len(t)
                    and t[b].word == "."
                    and b + 1 < len(t)
                ):
                    continue
                if first and t[first - 1].pos in ("ADJ", "DET", "PRON") and t[first].pos == "NOUN":
                    continue
                if (
                    b < len(t)
                    and t[b].pos in ("PUNCT", "CCONJ", "AUX", "VERB")
                    and t[h].pos == "ADJ"
                    and len(seq) == 2
                ):
                    continue
                if any(x.lemma == "который" for x in t[b : b + 3]):
                    continue
                if first and t[first - 1].word.lower() in ("из", "через") and len(seq) == 2:
                    continue
                if first and t[first - 1].pos == "NOUN" and t[h].pos == "PROPN":
                    head = t[seq[0][2]]
                    if not (
                        head.rel == "appos"
                        and head.head == first - 1
                        and _feat(t[first - 1], "Number") == "Plur"
                        and _feat(head, "Case") == _feat(t[first - 1], "Case")
                    ):
                        continue
                if not first and t[first].pos != "PROPN":
                    continue
                if (
                    len(seq) == 2
                    and t[h].pos == "ADJ"
                    and any(
                        t[k].word.casefold().endswith(("ский", "ская", "ское", "ские"))
                        for k in (first, b - 1)
                    )
                ):
                    continue
                groups.append(seq)
    for row in groups:
        a, b = row[0][0], row[-1][1]
        if not any((o[0][0] < a <= b <= o[-1][1]) or (o[0][0] <= a <= b < o[-1][1]) for o in groups):
            if _coord_safe(t, row):
                yield row


def _coords(t, fan):
    ids = tuple(range(len(t)))
    for row in _coord_seqs(t, fan):
        a, b, h = row[0][0], row[-1][1], row[0][2]
        n = len(row)
        shape = _tokpos(t[h])
        idx = tuple(range(n))
        # Prefer shorter movements, even in a long enumeration.
        opts = sorted(permutations(idx), key=lambda p: sum(abs(i - j) for i, j in enumerate(p)))[1:33]

        # A leading plural modifier may describe every noun. Keep it at
        # the same edge if a bare item follows, never introduce that reading.
        def shared(p):
            first, second = row[p[0]], row[p[1]]
            if (
                shape == "NOUN"
                and t[first[0]].pos == "ADJ"
                and _feat(t[first[0]], "Number") == "Plur"
                and second[0] == second[2]
            ):
                return p[0]
            return None

        # A long list of names may be alphabetized without saying so.
        # Preserve its letter groups even when the names within one group
        # can vary. Three-letter runs can easily arise by coincidence.
        initials = tuple(t[i].word[:1].casefold() for i, _, _ in row)
        alphabetical = (
            shape in {"LAT", "PROPN"}
            and n >= 5
            and initials in (tuple(sorted(initials)), tuple(sorted(initials, reverse=True)))
        )
        anchor = shared(idx)
        for perm in opts:
            if shared(perm) != anchor:
                continue
            if alphabetical and any(initials[i] != initials[j] for i, j in enumerate(perm)):
                continue
            block = []
            for j, k in enumerate(perm):
                if j:
                    block.append(row[j - 1][1])
                block.extend(range(*row[k][:2]))
            yield (
                ids[:a] + tuple(block) + ids[b:],
                "group-" + shape + str(n),
                1.2 + 0.12 * sum(i != j for i, j in enumerate(perm)),
            )


def _part(t, fan, spans):
    """Postposed complete participial phrases may precede an unmodified noun."""
    for j, u in enumerate(t):
        if (
            not spans[j]
            or u.rel != "acl"
            or u.pos != "VERB"
            or "VerbForm=Part" not in u.feats
            or u.head < 0
        ):
            continue
        a, b = spans[j]
        if a < 2 or t[a].word != ",":
            continue
        a += 1
        if b > j and t[b - 1].pos == "PUNCT":
            b -= 1
        if u.head != a - 2:
            continue
        noun = t[u.head]
        if (
            noun.pos != "NOUN"
            or _feat(noun, "Case") != _feat(u, "Case")
            or _feat(noun, "Number") != _feat(u, "Number")
        ):
            continue
        if _feat(u, "Number") == "Sing" and _feat(noun, "Gender") != _feat(u, "Gender"):
            continue
        if any(k > u.head and k != j and t[k].pos != "PUNCT" for k in fan[u.head]):
            continue
        if any(t[k].pos in ("PUNCT", "PART", "SCONJ", "AUX", "CCONJ") for k in range(a, b)):
            continue
        if not (
            2 <= b - a <= 4
            or (b - a == 5 and a == j and "Voice=Pass" in u.feats and t[a + 1].pos == "ADP")
        ):
            continue
        start = u.head
        if not start or t[start - 1].pos in ("ADJ", "DET", "PRON", "NUM", "PROPN", "CCONJ"):
            continue
        if b < len(t) and t[b].word not in (",", ".", "!", ";"):
            continue
        if (
            b < len(t)
            and t[b].word == ","
            and (
                b + 1 >= len(t)
                or t[b + 1].pos not in ("VERB", "AUX")
                or noun.head != b + 1
                or "Variant=Short" in t[b + 1].feats
            )
        ):
            continue
        if u.head and t[u.head - 1].pos == "ADP" and _feat(noun, "Case") != "Loc":
            continue
        ids = tuple(range(len(t)))
        tail = b + (b < len(t) and t[b].word == ",")
        yield ids[:start] + ids[a:b] + ids[start : a - 1] + ids[tail:], "part", 1.8


def _insert(t, a, b, dest):
    """Detach a comma-delimited phrase, then restore commas at the target."""
    end = len(t) - int(t[-1].word in (".", "!", "?"))
    if a <= dest <= b:
        return
    left = a - int(a > 0)
    right = b + int(b < end)
    full = tuple(range(len(t)))
    if left <= dest <= right:
        return
    keep = full[:left] + full[right:]
    p = dest - (right - left if dest > right else 0)
    if (
        p > 0
        and t[keep[p - 1]].pos == "PUNCT"
        or p < len(keep)
        and t[keep[p]].word in (",", "—", "-", ";")
    ):
        return
    return keep[:p] + ((",",) if p else ()) + full[a:b] + ((",",) if dest < end else ()) + keep[p:]


def _isolated(t, fan, spans):
    h = next((k for k, u in enumerate(t) if u.rel == "root"), None)
    if h is None or t[h].pos not in ("VERB", "ADJ", "NOUN", "ADV"):
        return
    sub = next((k for k in fan[h] if _rel(t[k]) == "nsubj" and spans[k]), None)
    subj = spans[sub] if sub is not None and _agrees(t, fan, h, sub) else None
    if subj and (subj[1] > h or not _subject(t, *subj)):
        subj = None
    for i, a, b, kind, current in _isolates(t, spans):
        if kind != "converb" or b - a > 12:
            continue
        if not subj or any(u.pos == "PUNCT" or "VerbForm=Fin" in u.feats for u in t[a:b]):
            continue
        x, y = subj
        if (
            current == "inside"
            and a == y + 1
            and not x
            and b < h
            and t[x].word.lower() not in ("сам", "сама", "сами", "само")
        ):
            if order := _insert(t, a, b, 0):
                yield order, "gerund-first", 1.3
        if current == "first" and b + 1 == x and t[x].word[0].isalpha():
            if order := _insert(t, a, b, y):
                yield order, "gerund-after", 1.3
        if (
            current == "last"
            and not x
            and h < a
            and "Aspect=Imp" in t[i].feats
            and "Aspect=Imp" in t[h].feats
            and not any(
                v.pos in ("PUNCT", "CCONJ", "SCONJ", "VERB", "AUX", "PART") for v in t[h + 1 : a - 1]
            )
        ):
            if order := _insert(t, a, b, 0):
                yield order, "gerund-last", 1.7
            if order := _insert(t, a, b, y):
                yield order, "gerund-last-after", 1.7
    if not subj:
        return
    x, y = subj
    options = [(0, j, y) for j in range(1, min(9, x)) if t[j].word == "," and j + 1 == x]
    options.extend(
        (y + 1, j, 0)
        for j in range(y + 2, min(y + 10, h))
        if not x and t[y].word == "," and t[j].word == ","
    )
    for a, b, target in options:
        seg = " ".join(z.word.lower() for z in t[a:b])
        if not re.fullmatch(
            r"(?:например|впрочем|вероятно|в частности|к сожалению|конечно|к счастью|во всяком случае|по всей видимости|как (?:правило|считается)|по-видимому|по (?:\w+ )?(?:словам|мнению|сведениям|данным|оценке|подсчётам|подсчетам|свидетельству|версии|преданию)(?: \w+){0,4})",
            seg,
        ):
            continue
        if order := _insert(t, a, b, target):
            yield order, "aside", 1.4


_MOBILE = _TIME_E | frozenset("сперва сначала нередко впервые".split())
_REVERSE = _MOBILE | frozenset(
    "также самостоятельно бесследно одновременно удачно снова специально окончательно".split()
)
_SUBJ_PREF = frozenset(
    "после до при спустя через перед благодаря вследствие со с по в во к за из-за".split()
)
_SUBJ_REV = frozenset("после до при спустя через перед благодаря вследствие со с в во к".split())


def _anchor(t, i):
    return (
        _left(t, i)
        or i > 0
        and t[i - 1].word.lower()
        in ("и", "а", "что", "однако", "поэтому", "когда", "если", "поскольку", "где")
    )


def _frame_safe(t, a, b, s, prev):
    if (
        b - a < 2
        or not _phrase(t, a, b)
        or b - a > 9
        or t[a].word.lower() not in (_SUBJ_PREF if prev else _SUBJ_REV)
    ):
        return False
    if t[a].word.lower() in ("в", "во", "по", "к", "за"):
        if (time := _calendar(t, a)) and time[0] == b:
            return True
        if t[a + 1].word.lower() in (
            "дальнейшем",
            "итоге",
            "последующем",
            "начале",
            "середине",
            "конце",
            "ближайшее",
            "настоящее",
            "своё",
            "свое",
            "последнее",
            "этом",
            "тот",
            "то",
            "ту",
            "те",
            "то",
            "следующем",
            "последнем",
        ):
            return True
        if b - a > 4 or t[b - 1].pos not in ("PROPN", "NOUN") or t[s.root].pos not in ("PRON", "PROPN"):
            return False
        if any(t[k].rel in ("nmod", "appos") for k in range(a, b)):
            return False
    if t[b - 1].pos in ("DET", "ADP", "PRON"):
        return False
    if any(t[k].pos == "PROPN" and _feat(t[k], "Case") == "Nom" for k in range(a, b)):
        return False
    if b - a + s.size > 10 or b - a > 8 and s.size > 1:
        return False
    return True


def _auxiliary(t, fan, win):
    """Place an optional time/frequency marker next to the subject or auxiliary."""
    for h, row in win:
        if t[h].pos not in ("VERB", "ADJ", "NOUN"):
            continue
        row = _complex(t, row)
        for g, p in zip(row, row[1:]):
            a, b, c = g.start, g.stop, p.stop
            if (g.role, p.role) in (
                ("advmod", "nsubj"),
                ("nsubj", "advmod"),
                ("obl", "nsubj"),
                ("nsubj", "obl"),
            ):
                s, d = (g, p) if g.role == "nsubj" else (p, g)
                if (
                    c > h
                    or h - c > 4
                    or not _anchor(t, a)
                    or not _subject(t, s.start, s.stop)
                    or not _agrees(t, fan, h, s.root)
                ):
                    continue
                if t[s.start].word.lower() in ("сам", "сама", "сами", "само") or any(
                    t[k].pos not in ("AUX", "ADV", "DET", "PART", "ADP", "NUM", "NOUN")
                    for k in range(c, h)
                ):
                    continue
                if d.role == "advmod":
                    if d.size != 1 or t[d.root].pos != "ADV" or t[d.root].word.lower() not in _MOBILE:
                        continue
                    yield _slot(t, a, b, c), "adverb-subject", 1.3
                if d.role == "obl" and _frame_safe(t, d.start, d.stop, s, d == g):
                    yield _slot(t, a, b, c), "frame-tail" if d == g else "frame-front", 1.55
            if (g.role, p.role) not in (("advmod", "H"), ("H", "advmod")):
                continue
            v, d = (g, p) if g.role == "H" else (p, g)
            mark = t[d.root].word.lower()
            if d.size != 1 or t[d.root].pos != "ADV" or mark not in _REVERSE:
                continue
            if t[h].pos != "VERB" or not _vbound(t, fan, h):
                continue
            if any(_SCOPE.fullmatch(t[k].word) for k in range(a, c)):
                continue
            if (
                v.size == 2
                and t[v.start].pos == "AUX"
                and d == g
                and mark in ("также", "впоследствии", "специально", "окончательно")
            ):
                yield _slot(t, a, b, b + 1), "adverb-aux", 1.35
            if not _left(t, a) and t[a - 1].pos not in ("NOUN", "ADV", "PRON", "PROPN", "CCONJ"):
                continue
            # A postverbal "также" can focus the following object, even
            # when the original sentence contrasted two subjects.
            if mark == "также" and not any(k > h and _rel(t[k]) == "nsubj" for k in fan[h]):
                continue
            if d == g and not (
                mark in ("также", "впоследствии")
                and c < len(t)
                and t[c].pos in ("NOUN", "PROPN", "ADJ", "ADP", "DET", "PRON")
                or mark in ("затем", "также")
                and t[h].lemma == "мочь"
                and c < len(t)
                and "VerbForm=Inf" in t[c].feats
            ):
                continue
            if d == p and mark not in (
                "также",
                "снова",
                "вновь",
                "сперва",
                "удачно",
                "самостоятельно",
                "одновременно",
                "там",
                "бесследно",
                "впоследствии",
            ):
                continue
            if d == p and c < len(t) and t[c].word.lower() in ("как", "же", "ли", "бы"):
                continue
            yield _slot(t, a, b, c), "adverb-post" if d == g else "adverb-pre", 1.6


def _calendar_extra(t, fan, win):
    """Reverse a trailing, anchored calendar frame in a finite clause."""
    for h, row in win:
        if t[h].pos != "VERB" or not (v := _vbound(t, fan, h)):
            continue
        a, b = v
        row = _complex(t, row)
        sub = next(
            (
                x
                for x in row
                if x.role == "nsubj" and _subject(t, x.start, x.stop) and _agrees(t, fan, h, x.root)
            ),
            None,
        )
        for x in row:
            if x.role != "obl":
                continue
            i = x.start
            if i >= len(t) or not (cal := _calendar(t, i)):
                continue
            j, _ = cal
            if x.stop != j or j < len(t) and t[j].pos not in ("PUNCT", "ADP"):
                continue
            if j < len(t) and t[j].word in ("-", "—", "–"):
                continue
            if i >= b and i - b < 7:
                if i > b and not _phrase(t, b, i):
                    continue
                if sub and sub.stop == a and _left(t, sub.start):
                    yield _slot(t, sub.start, i, j), "calendar-front", 1.25
                    if t[a].pos == "AUX" or i > b:
                        yield _slot(t, a, i, j), "calendar-medial", 1.4
                elif _left(t, a):
                    yield _slot(t, a, i, j), "calendar-post", 1.6
                if (
                    i > b
                    and t[b].pos == "ADP"
                    and any(y.start == b and y.stop == i and y.role == "obl" for y in row)
                ):
                    yield _slot(t, b, i, j), "calendar-verb", 1.45
            if j <= a and i >= 2:
                p = next((x for x in row if x.stop == i and x.role == "obl" and _left(t, x.start)), None)
                if p and t[p.start].pos == "ADP" and _phrase(t, p.start, p.stop):
                    yield _slot(t, p.start, i, j), "calendar-early", 1.45


def _scope_guard(t, order, kind, a, b):
    """Block ambiguous temporal scope, name order and preposition allomorphs."""
    if kind == "post-adv" and t[b - 1].word.casefold() == "также":
        return False
    if kind == "date-before-verb" and not a and (b == len(t) or t[b].word == "."):
        return False
    if (
        kind == "frame-front"
        and a
        and t[a - 1].word == ","
        and any("VerbForm=Part" in u.feats for u in t[:a])
    ):
        return False
    if kind.startswith("frame"):
        first = t[a].word.casefold()
        if first == "для" and t[a + 1].word.casefold() in ("его", "её", "ее", "их"):
            return False
        if first == "после":
            # "После возвращения она…" may concern someone else's return.
            subject = next((x for x in t[a:b] if _rel(x) == "nsubj"), None)
            if subject is None:
                return False
            if subject.pos == "PRON" and a:
                return False
            if (
                subject.pos == "NOUN"
                and _feat(subject, "Animacy") != "Anim"
                and any(_rel(v) == "nmod" and _feat(v, "Case") == "Gen" for v in t[a : order[a]])
            ):
                return False
    if kind.startswith("group"):
        prep = t[a - 1].word.casefold() if a else ""
        if prep in ("со", "во", "ко", "обо", "изо", "ото", "подо", "надо", "передо"):
            return False
        onset = t[order[a]].word.casefold()
        if prep == "о" and onset[:1] in "аэиоу":
            return False
        if prep == "об" and onset[:1] not in "аэиоу":
            return False
        if prep in ("в", "с") and len(onset) > 1 and onset[1] not in "аеёиоуыэюя":
            if onset[0] in ("вф" if prep == "в" else "сзшжщ"):
                return False
        if "PROPN" in kind:
            for x in t[a:b]:
                if x.pos != "PROPN" or x.head < 0:
                    continue
                parent = t[x.head]
                if (
                    "VerbForm=Conv" in parent.feats
                    or _feat(x, "Case") == "Acc"
                    or _rel(x) == "obj"
                    or _rel(x) == "obl"
                    and parent.pos == "VERB"
                    and a
                    and t[a - 1].pos != "ADP"
                ):
                    return False
        if "LAT" in kind and (
            (a and _tokpos(t[a - 1]) == "LAT") or (b < len(t) and _tokpos(t[b]) == "LAT")
        ):
            return False
    if (
        kind == "calendar-front"
        and b + 1 < len(t)
        and t[b].word == ","
        and t[b + 1].word.casefold() == "и"
    ):
        if b + 2 >= len(t) or not _calendar(t, b + 2):
            return False
    if (
        kind == "time-postverb"
        and a
        and any(_YEAR.fullmatch(x.word) for x in t[:a])
        and any(_YEAR.fullmatch(x.word) for x in t[b:])
    ):
        return False
    return True


def _modal(t, fan, spans):
    """Move a complete object of an impersonal modal before or after its infinitive."""
    for h, v in enumerate(t):
        if v.word.lower() not in ("можно", "нужно", "необходимо", "надо", "следует"):
            continue
        if any(
            (t[k].rel in ("nsubj", "conj", "advcl") or _SCOPE.fullmatch(t[k].word))
            and not any(u.word == ";" for u in t[min(h, k) : max(h, k)])
            for k in fan[h]
        ):
            continue
        if h + 1 >= len(t) or t[h + 1].head != h or "VerbForm=Inf" not in t[h + 1].feats:
            continue
        for j in (*fan[h], *fan[h + 1]):
            if t[j].rel != "obj" or not spans[j] or t[j].pos not in ("NOUN", "PROPN"):
                continue
            a, b = spans[j]
            if not _phrase(t, a, b) or b - a > 5 or any(x.pos == "VERB" for x in t[a:b]):
                continue
            if b == h and _left(t, a):
                yield _slot(t, a, h, h + 2), "modal-verb", 1.4
            if a == h + 2 and _left(t, h):
                yield _slot(t, h, a, b), "modal-object", 1.55


def _recipients(t, win):
    """A complete animate recipient may precede the direct object."""
    for h, row in win:
        if t[h].pos != "VERB":
            continue
        row = _complex(t, row)
        for obj, recv in zip(row, row[1:]):
            if obj.role != "obj" or recv.role not in ("iobj", "obl") or obj.start != h + 1:
                continue
            a, b, c = obj.start, obj.stop, recv.stop
            rec = t[recv.root]
            if (
                _feat(rec, "Case") != "Dat"
                or _feat(rec, "Animacy") != "Anim"
                or rec.pos != "NOUN"
                or t[obj.root].pos != "NOUN"
                or _feat(t[obj.root], "Case") != "Acc"
                or not _phrase(t, a, c)
                or any(v.pos in ("ADP", "VERB") for v in t[a:c])
                or c - a > 7
            ):
                continue
            yield _slot(t, a, b, c), "receiver", 1.5


def _propose(t, fan, spans, win):
    yield from _subjects(t, fan, win)
    yield from _verb_dates(t, fan, spans)
    yield from _coords(t, fan)
    yield from _part(t, fan, spans)
    yield from _isolated(t, fan, spans)
    yield from _auxiliary(t, fan, win)
    yield from _calendar_extra(t, fan, win)
    yield from _modal(t, fan, spans)
    yield from _recipients(t, win)


def _emit(s, t, off, f, fan, spans, win):
    matches = tuple(_TOKEN.finditer(s))
    seen = set()
    for order, kind, cost in _propose(t, fan, spans, win):
        if order in seen:
            continue
        seen.add(order)
        a, b = _changed(order, len(t))
        if (
            b - a > 22
            or any(k in f for k in range(a, b))
            or a
            and t[a - 1].word in ("—", "–", "-")
            or b < len(t)
            and t[b].word in ("—", "–", "-")
            or not t[0].word[0].isupper()
            and not t[0].word[0].isdigit()
        ):
            continue
        # A sentence-initial adjective or noun may begin a proper title,
        # e.g. Большой театр. The parser often tags this as two common words.
        if not a and t[0].pos in ("NOUN", "ADJ") and t[0].word.istitle():
            continue
        if not a and not t[order[0]].word[0].isalnum():
            continue
        if not _scope_guard(t, order, kind, a, b):
            continue
        candidate = _spell(t, matches, order)
        if candidate == s or Counter(words(candidate)) != Counter(words(s)):
            continue
        e = local_edit(s, candidate, off, "flex-" + kind, cost)
        if (
            e
            and "/" not in e.text
            and not any(ch.isspace() and ch != " " for ch in s[e.start - off : e.end - off])
        ):
            yield e


_LATER_ORDINAL = re.compile(
    r"(?i)^\s*(?:(?:из|среди)\s+них\s+)?(?:перв(?:ый|ая|ое|ые|ого|ой|ому|ым|ую|ых|ыми)|втор\w*|трет\w*|последн\w*|"
    r"соответственно)\b"
)


_LINKED_ORDER = re.compile(
    r"(?i)\b(?:соответственно|в (?:указанном|том же) порядке|"
    r"(?:перв\w*|втор\w*|трет\w*|последн\w*) из (?:них|перечисленных)|"
    r"перв\w*[^.!?]{1,120}\bвтор\w*)\b"
)


def edits(text: str, folder: Path) -> list[Edit]:
    """Collect word-order alternatives. Paths refer to the local studio bundle."""
    if len(_RUS.findall(text)) < 5:
        return []
    parser = _load("ru", (Path(folder) / "parser").resolve())
    output = []
    blocked, _ = _protected(text)
    for off, s in sentences(text):
        if _SKIP.search(s) or len(s) > 1100 or not _RUS.search(s):
            continue
        seq = tuple(_TOKEN.findall(s))
        if not 4 <= len(seq) <= 100 or seq[-1] == "?" or (f := _frozen(seq)) is None:
            continue
        t = parser.parse(seq)
        if not t:
            continue
        fan, spans = _topology(t)
        win = list(_windows(t, fan, spans))
        # An order-sensitive link can appear well into a following sentence.
        after = text[off + len(s) : off + len(s) + 480]
        next_rank = _LATER_ORDINAL.match(after) or _LINKED_ORDER.search(after)
        for e in _emit(s, t, off, f, fan, spans, win):
            if e.kind.startswith("flex-group"):
                original = text[e.start : e.end]
                if next_rank or (
                    (" и " in original or " или " in original)
                    and text.casefold().count(original.casefold()) > 1
                ):
                    continue
            if not any(blocked[e.start : e.end]):
                output.append(e)
    return output
