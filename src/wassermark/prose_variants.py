"""Finite, publicly re-readable Russian editorial choices in existing prose.

This is an experimental inventory, not semantic inference. Every successful
render is parsed again and checked against the complete original inventory.
No original text, registry, seed or trained model is needed by collect/read.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import math
import operator
import re
from typing import Iterable

from .lexical import lexical_slots
from .prose_catalog import EXTRA


@dataclass(frozen=True)
class Slot:
    start: int
    end: int
    variants: tuple[str, ...]
    family: str
    current: int


class VariantError(ValueError):
    """No verified round trip, or an invalid request."""


# Keep punctuation, capitalisation, spaces and ё/e out of the information
# alphabet. Preserve the source's spelling where both spellings are common.
def _visible(text):
    return tuple(re.findall(r"[а-я]+|[a-z]+|\d+", text.casefold().replace("ё", "е")))


def _upper(text):
    return text[0].upper() + text[1:]


def _lower(text):
    return text[0].lower() + text[1:]


def _slot(text, start, end, forms, family):
    variants = tuple(forms)
    original = text[start:end]
    if original not in variants and family in {"when", "when_subject"}:
        # A retyped age may lose the dots on ё. Never make that distinction
        # an additional radix or change the submitted spelling on a no-op.
        for value in variants:
            if value.replace("ё", "е") == original and "возрасте " in value:
                original = value
                break
    if len(variants) < 2 or original not in variants:
        return None
    if len(set(map(_visible, variants))) != len(variants):
        return None
    return Slot(start, end, variants, family, variants.index(original))


# A closed editorial vocabulary. Each lexical *surface* in a family has
# exactly the same order during reading. A right guard applies to all forms.
_INDEX = defaultdict(list)


def _add(family, forms, after=""):
    key = tuple(forms.split("|"))
    if len(set(map(_visible, key))) != len(key):
        raise ValueError(family)
    guard = re.compile(after) if after else None
    for form in key:
        _INDEX[form.split()[0]].append((form, key, family, guard))


def _past(family, masculine, feminine, plural, after=""):
    for row in (masculine, feminine, plural):
        if row:
            _add(family, row, after)


_STUDY = r"(?:в|на|под|у|за|по)\b"
_AT = r"(?:в|во|на|у|под|при|из|по|с|со|вместе)\b"
_FIELD = (r"(?:музык|живопис|рисован|литератур|чтени|поэзи|фотограф|спорт|математик|"
          r"физик|хими|биологи|астрономи|истори|театро|шахмат|футбол|программирован|моделирован)")
_PROF = (r"(?:учителем|учительницей|преподавателем|врачом|инженером|редактором|корреспондентом|"
         r"журналистом|переводчиком|архитектором|тренером|библиотекарем|художником|директором|"
         r"научным сотрудником|в школе|в университете|в институте|в редакции|в газете|"
         r"в музее|в архиве|в библиотеке|в больнице|в лаборатории|на заводе|на фабрике)\b")
_PRINT = r"(?:книг|роман|сборник|статья|очерк|рассказ|повест|монограф|его|её|ее|их|перв|нов)"
for appeared, born in (("появился", "родился"), ("появилась", "родилась")):
    _add("birth", f"{born}|{appeared} на свет",
         r"(?:в|во|на|под|близ|рядом|недалеко|зимой|осенью|весной|летом)\b|\d{1,2} ")
_past("relocation", "переехал|перебрался", "переехала|перебралась",
      "переехали|перебрались", r"(?:в|во|из|на|к) (?:[А-ЯЁ]|город|деревн|село|пос[её]л|семь|родител|новую квартиру|другой город|столиц)")
_past("arrival_back", "вернулся|возвратился", "вернулась|возвратилась",
      "вернулись|возвратились", r"(?:в|во|из|на|к|домой|обратно)\b")
_past("work", "работал|трудился", "работала|трудилась", "работали|трудились", _PROF)
_past("study", "учился|обучался", "училась|обучалась", "учились|обучались", _STUDY)
_past("participation", "участвовал|принимал участие", "участвовала|принимала участие",
      "участвовали|принимали участие", r"(?:в|во)\b")
_past("organizing", "участвовал в организации|принимал участие в организации",
      "участвовала в организации|принимала участие в организации",
      "участвовали в организации|принимали участие в организации", r"(?:конференц|фестивал|выстав|съезд|конкурс|встреч)")
_past("publishing", "опубликовал|напечатал", "опубликовала|напечатала", "опубликовали|напечатали",
      r"в (?:журнале|газете|сборнике|издании|альманахе)\b")
_past("printed", "вышел в свет|был опубликован", "вышла в свет|была опубликована",
      "вышли в свет|были опубликованы", _PRINT)
_past("continued_study", "продолжил учёбу|продолжил обучение", "продолжила учёбу|продолжила обучение",
      "продолжили учёбу|продолжили обучение", _STUDY)
_past("abroad", "уехал за границу|уехал за рубеж", "уехала за границу|уехала за рубеж",
      "уехали за границу|уехали за рубеж")
_past("initiated_interest", "увлёкся|стал увлекаться", "увлеклась|стала увлекаться",
      "увлеклись|стали увлекаться", _FIELD)
# Changing a noun's case never crosses a coordinated or qualified object.
_SINGLE_OBJECT = r"(?:$|(?:в|на|под|во|при|по|с|затем|а|и)\b|, (?:а|затем|после|когда|где|позже)\b)"
for ending in ("", "а", "и"):
    start = "начал" + ending
    became = "стал" + ending
    _add("start_activity", f"{start}|{became}",
         r"(?:работать|учиться|обучаться|преподавать|заниматься|изучать|писать|публиковать|печататься|"
         r"публиковаться|рисовать|выступать|сотрудничать|собирать|сочинять|готовить|посещать|"
         r"путешествовать|играть|тренироваться|вести|исследовать|читать)\b")
    _add("first_steps", f"{start} трудовую деятельность|{start} трудовой путь", _AT + "|" + _PROF)
    _add("staff", f"работал{ending} в должности|занимал{ending} должность",
         r"(?:директор|редактор|начальник|заведующ|руководител|председател|профессор|доцент|заместител)")
    _add("travelled", f"ездил{ending} за границу|ездил{ending} за рубеж")
    for acc, loc in (("школу", "школе"), ("гимназию", "гимназии"), ("лицей", "лицее"),
                     ("институт", "институте"), ("университет", "университете"), ("колледж", "колледже"),
                     ("училище", "училище"), ("академию", "академии"), ("аспирантуру", "аспирантуре"),
                     ("техникум", "техникуме"), ("среднюю школу", "средней школе"),
                     ("музыкальную школу", "музыкальной школе"), ("художественную школу", "художественной школе")):
        _add("graduation", f"окончил{ending} {acc}|завершил{ending} обучение в {loc}", _SINGLE_OBJECT)
    for obj, loc in (("математику", "математике"), ("физику", "физике"), ("историю", "истории"),
                     ("литературу", "литературе"), ("химию", "химии"), ("биологию", "биологии"),
                     ("музыку", "музыке"), ("рисование", "рисованию"), ("живопись", "живописи")):
        _add("teaching", f"преподавал{ending} {obj}|вёл занятия по {loc}" if not ending else
             f"преподавал{ending} {obj}|вел{ending} занятия по {loc}",_SINGLE_OBJECT)
for group, forms in [
    ("graduation_time", "по окончании школы|после окончания школы"),
    ("graduation_time", "по окончании института|после окончания института"),
    ("graduation_time", "по окончании университета|после окончания университета"),
    ("graduation_time", "по окончании учёбы|после окончания учёбы"),
    ("graduation_time", "по окончании обучения|после окончания обучения"),
    ("return", "по возвращении|после возвращения"), ("return", "по приезде|после приезда"),
    ("abroad", "за границей|за рубежом"), ("national", "в разных странах|в различных странах"),
    ("example", "к примеру|например"),
]:
    _add(group, forms, r",$|,\s" if group=="example" else "")
_add("located", "рядом с|по соседству с", r"(?:домом|школой|парком|зданием|музеем|театром|библиотекой)\b")
_add("supporting", "при участии|с участием", r"(?:коллег|друзей|учител|ученик|студент|педагог|специалист)")

for item in EXTRA:
    _add(*item)


# Promotion of a time phrase to the beginning of a clause is reversible.
# Never move the phrase across a verb, another clause, or a modifier.
_TIME = {}
for row in (
    "затем|потом|после этого", "позже|позднее|впоследствии", "сначала|вначале|сперва",
    "в детстве|в детские годы", "с детства|с детских лет",
    "в юности|в юные годы", "с юности|с юных лет",
    "в молодости|в молодые годы",
    "в школьные годы|в годы учёбы в школе",
    "в студенческие годы|в годы студенчества",
    "в свободное время|на досуге",
    "в то время|в ту пору",
    "долгое время|длительное время", "много лет|на протяжении многих лет|в течение многих лет",
    "несколько лет|на протяжении нескольких лет|в течение нескольких лет",
    "в разные годы|в различные годы",
    "вместе с коллегами|совместно с коллегами",
    "вместе с друзьями|совместно с друзьями",
    "вместе с учениками|совместно с учениками",
    "вместе с семьёй", "вместе с семьей",
    "каждый год|ежегодно", "каждый месяц|ежемесячно",
    "в том же году", "тогда же", "в следующем году", "на следующий год",
    "в настоящее время|сейчас", "с тех пор",
    "в период учёбы|во время учёбы",
    "во время обучения|в период обучения",
    "по окончании школы|после окончания школы", "по окончании института|после окончания института",
    "по окончании университета|после окончания университета",
    "по окончании учёбы|после окончания учёбы",
    "по окончании обучения|после окончания обучения",
    "вскоре", "тогда", "теперь", "однажды", "постепенно", "поначалу",
):
    for v in row.split("|"):
        _TIME[v] = tuple(row.split("|"))
for duration in ("год", "два года", "три года", "четыре года", "пять лет", "шесть лет",
                 "семь лет", "восемь лет", "девять лет", "десять лет", "несколько лет",
                 "месяц", "два месяца", "три месяца", "несколько месяцев", "неделю",
                 "две недели", "несколько недель", "день", "два дня", "несколько дней"):
    terms = ("через " + duration, "спустя " + duration, duration + " спустя")
    for term in terms:
        _TIME[term] = terms
MONTHS = "января|февраля|марта|апреля|мая|июня|июля|августа|сентября|октября|ноября|декабря"
_YEAR = r"(?:1[0-9]{3}|20[0-9]{2})"
_M = "(?:" + MONTHS + ")"
# The plain form takes the accusative, while «в возрасте» requires the
# genitive, including the counted noun. Map both surface forms back to
# the identical ordered pair to keep the reader and writer synchronized.
_AGES = {}
def _record_age(short, full):
    pair = ("в " + short, "в возрасте " + full)
    for variant in pair:
        _AGES[variant] = pair
        _AGES[variant.replace("ё", "е")] = pair


for number in range(1, 100):
    last = number % 10 if number // 10 != 1 else 0
    direct = "год" if last == 1 else "года" if 2 <= last <= 4 else "лет"
    genitive = "года" if last == 1 else "лет"
    _record_age(f"{number} {direct}", f"{number} {genitive}")

_record_age("один год", "одного года")
for direct, genitive in (("два", "двух"), ("три", "трёх"), ("четыре", "четырёх")):
    _record_age(direct + " года", genitive + " лет")
for direct, genitive in (
    ("пять", "пяти"), ("шесть", "шести"), ("семь", "семи"),
    ("восемь", "восьми"), ("девять", "девяти"), ("десять", "десяти"),
    ("одиннадцать", "одиннадцати"), ("двенадцать", "двенадцати"),
    ("тринадцать", "тринадцати"), ("четырнадцать", "четырнадцати"),
    ("пятнадцать", "пятнадцати"), ("шестнадцать", "шестнадцати"),
    ("семнадцать", "семнадцати"), ("восемнадцать", "восемнадцати"),
    ("девятнадцать", "девятнадцати"), ("двадцать", "двадцати"),
    ("тридцать", "тридцати"), ("сорок", "сорока"), ("пятьдесят", "пятидесяти"),
    ("шестьдесят", "шестидесяти"), ("семьдесят", "семидесяти"),
    ("восемьдесят", "восьмидесяти"), ("девяносто", "девяноста"),
):
    _record_age(direct + " лет", genitive + " лет")


_TEMP = re.compile(
    r"(?P<period>(?:в течение|на протяжении) (?P<span>(?:[1-9]\d?|двух|трёх|четырёх|пяти|шести|семи|восьми|девяти|десяти) (?:лет|года|месяцев|месяца)))"
    r"|(?P<age>" + "|".join(sorted(_AGES, key=lambda x: -len(x))) + r")"
    r"|(?P<simple>в " + _YEAR + r" году|с " + _YEAR + r" года|"
    r"(?:весной|зимой|осенью|летом) " + _YEAR + r" года|"
    r"\d{1,2} " + _M + r" " + _YEAR + r" года|"
    r"в (?:январе|феврале|марте|апреле|мае|июне|июле|августе|сентябре|октябре|ноябре|декабре) " + _YEAR + r" года)"
    r"|(?P<fixed>" + "|".join(sorted(_TIME, key=lambda x: -len(x))) + r")")
_PRON = {"он", "она", "они", "я", "мы"}
_SUBJECT = re.compile(r"(?:[Оо]н(?:а|и)?|[Яя]|[Мм]ы|[А-ЯЁ][а-яё]{1,}(?: [А-ЯЁ][а-яё]{1,}){0,2})(?= )")
_EXCLUDE = set("после через спустя год два три затем позже позднее сначала теперь потом тогда однажды многие много несколько каждый раньше вскоре город летом зимой весной осенью среди между перед около почти уже здесь однако это когда новый во его ее её ещё".split())
_FINITE = re.compile(
    r"(?:начал|стал|продолжил|завершил|окончил|получил|поступил|посетил|переехал|перебрался|"
    r"перебралась|перебрались|вышел|вышла|вошёл|возглавил|водил|возвратил|вернул|возвратился|"
    r"вернулся|вернулась|вернулись|возвратилась|возвратились|провёл|провел|провела|провели|"
    r"написал|издал|опубликовал|напечатал|создал|основал|открыл|занимал|участвовал|принял|"
    r"работал|трудил|учил|обучал|преподавал|выступал|изучал|играл|вёл|вела|вели|ездил|жил|"
    r"публиковал|принимал|собирал|сотрудничал|помогал|занял|выиграл|победил|защитил|"
    r"увлёкся|увлеклась|увлеклись|увлекал|интересовал|печатал|любил|рисовал|читал|решил|"
    r"родился|родилась|появился|появилась|встретил|познакомил|покинул|уехал|приехал|"
    r"был|состоял|назначен|служил|женил|поступал|сохранил|сталкивал|прожил|проживал|"
    r"присоединил|получал|готовил|проводил|поместил|научил|побывал|стоял|построил|руководил|взял|"
    r"работает|живёт|живет|выступает|преподаёт|учится|занимается|сотрудничает|руководит)"
    r"(?:а|и|ы|ся|ась|ись)?\b")


def _boundary(s, n):
    return not s[n:n+1] or not (s[n].isalnum() or s[n] in "_-‑")


def _time(s):
    m = _TEMP.match(_lower(s)) if s else None
    if not m or not _boundary(s, m.end()):
        return None
    if age := m.group("age"):
        terms = _AGES[age]
    elif span := m.group("span"):
        terms = ("в течение " + span, "на протяжении " + span)
    elif m.group("fixed"):
        terms = _TIME[m["fixed"]]
    else:
        terms = (m.group(),)
    if not age and s[:m.end()] not in terms and s[:m.end()] not in tuple(map(_upper, terms)):
        return None
    return m.end(), terms


def _subj(s):
    if not (m := _SUBJECT.match(s)):
        return None
    if m.group().lower() in _PRON:
        return m.end(), m.group().lower()
    if m.group().split()[0].lower() in _EXCLUDE:
        return None
    return m.end(), m.group()


def _front(s):
    # The same public analysis is possible in either order. The original
    # lexical subject, including all capitals in a proper name, is retained.
    for time_first in (True, False):
        a, b = (_time, _subj) if time_first else (_subj, _time)
        first = a(s)
        if not first or s[first[0]:first[0]+1] != " ":
            continue
        second = b(s[first[0]+1:])
        if not second:
            continue
        end = first[0]+1+second[0]
        if s[end:end+1] != " " or not _FINITE.match(s[end+1:]):
            continue
        (t, subject) = (first[1], second[1]) if time_first else (second[1], first[1])
        forms = tuple(f"{_upper(x)} {subject}" for x in t)
        forms += tuple(f"{_upper(subject)} {x}" for x in t)
        q = _slot(s, 0, end, forms, "when_subject")
        if q:
            return q
    return None


_BLOCK = re.compile(
    r"(?ms)\x60{3}.*?(?:\x60{3}|\Z)|\x60[^\x60\n]*\x60|«[^»]*»|“[^”]*”|„[^“]*“|\"[^\"\n]*\""
    r"|https?://\S+|www\.\S+|\S+@\S+|\[[^\]\n]+\]\([^)]*\)"
    r"|^[ \t]*(?:[-*#>•]|\d+[.)][ \t])[^\n]*$"
)
_RISK = re.compile(
    r"\b(?:не|ни|нет|только|без|лишь|исключительно|разве|возможно|наверное|вероятно|видимо|"
    r"якобы|почти|ровно|едва|всего|уже|ещё|еще|примерно|около|предположительно|вроде|"
    r"едва ли|будто|согласно|навряд|полагают|считается|формально|важнее|менее|"
    r"более|по словам|по данным|по версии|по мнению|должно быть|как минимум|на самом деле)\b", re.I)
_LETTER = re.compile("[а-яё]+", re.I)
_CHUNK = re.compile(r"[^.!?…\n;]+")
_PLAIN = frozenset({"example", "rephrase", "addition", "usual", "cause", "reason",
    "contrast", "purpose", "order", "initially", "first", "this_case", "cases", "situation",
    "situations", "by", "during", "basis", "time", "meaning", "for_example", "notice",
    "know", "more", "difference", "along", "support", "allow", "available",
    "adj_various", "adj_needed", "adj_simple", "form_use", "form_use_passive", "form_usage",
    "form_show", "form_consist", "form_rise", "form_fall", "form_state"})


def _line(text):
    """No slot crosses this sentence fragment, a quotation or a compound word."""
    if _RISK.search(text) or not text:
        return []
    found = []
    if front := _front(text):
        found.append(front)
    for m in _LETTER.finditer(text):
        start = m.start()
        if start and (text[start-1].isalnum() or text[start-1] in "_-‑"):
            continue
        if start and m.group()[0].isupper():
            continue
        cap = m.group()[0].isupper()
        part = text[start:start+160]
        time = _time(part)
        if time and len(time[1]) >= 2:
            end = start+time[0]
            nxt = text[end:].lstrip()
            prev = text[:start].rstrip().lower()
            # Avoid attaching a relative time to an explicit complement,
            # e.g. "позже назначенного срока" or "затем, чтобы".

            relative = any(term in time[1] for term in ("затем", "позже", "вначале", "сейчас"))
            age = any(term.startswith("в возрасте") for term in time[1])
            permit = (not relative or not prev or prev.split()[-1] in ("и", "а", "но"))
            if (permit and (not age or not prev)
                and (not nxt or nxt.startswith((',', ':')) or _FINITE.match(nxt) or _subj(nxt))
                and not (nxt.startswith(', чтобы') or nxt.startswith(', как'))
                and not re.search(r"\b(?:чуть|немного|гораздо|несколько|даже|так|стал|позже|ранее|уже|потом|только)$", prev)):
                terms = tuple(map(_upper, time[1])) if cap else time[1]
                if c := _slot(text, start, end, terms, "when"):
                    found.append(c)
        for form, forms, family, guard in _INDEX.get(m.group().lower(), ()):
            source = _upper(form) if cap else form
            end = start+len(source)
            if not text.startswith(source, start) or not _boundary(text, end):
                continue
            if guard and not guard.match(text[end:].lstrip()):
                continue
            if family in ("work", "study") and re.search(r"\b(?:как|будет|если|старался|хотел)$", text[:start].rstrip(), flags=re.I):
                continue
            if family in ("graduation", "teaching"):
                tail = text[end:].lstrip()
                if tail.startswith("и ") and not _FINITE.match(tail[2:]):
                    continue
            if cap:
                forms = tuple(map(_upper, forms))
            if c := _slot(text, start, end, forms, family):
                found.append(c)
    for old in lexical_slots(text):
        if old.family in _PLAIN and len(set(map(_visible, old.choices))) == len(old.choices):
            found.append(Slot(old.start, old.end, old.choices, "lex_" + old.family, old.current))
    slots, end = [], 0
    for c in sorted(found, key=lambda q:(q.start, -q.end, -len(q.variants))):
        if c.start >= end:
            slots.append(c)
            end = c.end
    return slots


def collect(text: str) -> list[Slot]:
    if not isinstance(text, str):
        raise TypeError("Ожидается текст")
    if not text:
        return []
    masked = _BLOCK.sub(lambda m: "\uFFFD"*len(m.group()), text)
    out = []
    for line in _CHUNK.finditer(masked):
        s = line.group().lstrip()
        off = line.end()-len(s)
        if not s or len(s)>4000:
            continue
        for c in _line(s):
            if "\uFFFD" not in s[c.start:c.end]:
                out.append(Slot(off+c.start, off+c.end, c.variants, c.family, c.current))
    return out


def read(text: str) -> list[tuple[int, int]]:
    return [(s.current, len(s.variants)) for s in collect(text)]


def capacity(text: str) -> int:
    return math.prod(len(s.variants) for s in collect(text)).bit_length()-1


def apply(text: str, choices: Iterable[int]) -> str:
    """Render one complete sequence. Ambiguity is an error, never a partial success."""
    slots, indices = collect(text), list(choices)
    if len(indices) != len(slots):
        raise VariantError("Число выбранных формулировок не совпадает с числом позиций")
    buf, end = [], 0
    for slot, raw in zip(slots, indices, strict=True):
        try:
            digit = operator.index(raw)
        except TypeError as e:
            raise VariantError("Номер варианта должен быть целым") from e
        if isinstance(raw, bool) or not 0 <= digit < len(slot.variants):
            raise VariantError("Нет такого варианта формулировки")
        chosen = text[slot.start:slot.end] if digit == slot.current else slot.variants[digit]
        buf.extend((text[end:slot.start], chosen))
        end = slot.end
    buf.append(text[end:])
    ans = ''.join(buf)
    after = collect(ans)
    if (len(after) != len(slots) or
        any(x.variants != y.variants or y.current != i or x.family != y.family
            for x, y, i in zip(slots, after, indices))):
        raise VariantError("После правки изменился разбор фразы. Передача отменена")
    return ans
