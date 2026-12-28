"""Conservative Russian word choices for ordinary explanatory prose.

No model calls, no extra sentences and no encoding through formatting. The
recipient only consumes visible words. The closed lexicon is editorial, not
a semantic equivalence oracle. Reject ambiguous contexts and keep the source.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import re


@dataclass(frozen=True)
class LexicalSlot:
    start: int
    end: int
    choices: tuple[str, ...]
    current: int
    costs: tuple[float, ...]
    family: str


@dataclass(frozen=True)
class _Rule:
    family: str
    forms: tuple[str, ...]
    guard: str = "plain"
    following: tuple[str, ...] = ()
    price: float = 1.0


# This vocabulary is deliberately closed. Never import entire thesaurus sets:
# matching part of speech fails for polysemy, aspect and government.
_RULES: list[_Rule] = []


def _add(family, forms, guard="plain", following="", price=1.0):
    _RULES.append(_Rule(family, tuple(forms.split("|")), guard, tuple(following.split()), price))


_add("duration", "на протяжении многих лет|в течение многих лет")
_add("usual_case", "в обычных условиях|при обычных условиях")
_add("presence", "при наличии|в случае наличия", "plain",
     "проблем ошибк вопрос дополнительн сомнени неисправност", price=1.35)
_add("process", "этот процесс|данный процесс", "nominal", price=1.3)
_add("change", "этот метод|данный метод", "nominal", price=1.3)
_add("rule", "это правило|данное правило", "nominal", price=1.3)
_add("feature", "эта особенность|данная особенность", "nominal", price=1.3)
_add("system", "эта система|данная система", "nominal", price=1.3)
_add("way", "этот подход|данный подход", "nominal", price=1.3)
_add("case", "этот способ|данный способ", "nominal", price=1.3)
_add("methods", "эти методы|данные методы", "nominal", price=1.3)
_add("processes", "эти процессы|данные процессы", "nominal", price=1.3)
_add("example", "например|к примеру", "intro")
_add("rephrase", "другими словами|иными словами", "intro")
_add("addition", "также|кроме того,|помимо этого,", "start")
_add("usual", "обычно|как правило,", "start")
_add("cause", "потому что|так как|поскольку", "cause")
_add("reason", "поэтому|по этой причине|вот почему", "start")
_add("contrast", "но|однако", "contrast")
_add("purpose", "чтобы|для того чтобы", "purpose", price=1.25)
_add("order", "затем|после этого", "sequence")
_add("initially", "сначала|вначале", "start")
_add("first", "прежде всего|в первую очередь", "plain")
_add("in_fact", "на самом деле|в действительности", "plain")
_add("now", "в настоящее время|сейчас", "now")
_add("second", "тоже|также", "subject")
_add("this_case", "в этом случае|в таком случае")
_add("cases", "в таких случаях|в подобных случаях")
_add("situation", "в этой ситуации|в такой ситуации")
_add("situations", "в таких ситуациях|в подобных ситуациях")
_add("by", "с помощью|при помощи")
_add("basis", "на основе|на основании", "plain",
     "данных результат наблюдени сведени измерени анализ расчёт расчет показател эксперимент")
_add("during", "в ходе|во время|в процессе", "plain",
     "эксперимент исследовани обучени тренировк наблюдени испытани проверк измерени тестировани")
_add("time", "со временем|с течением времени", "plain", price=1.15)
_add("meaning", "это значит|это означает", "that")
_add("for_example", "в качестве примера|как пример", "example")
_add("notice", "важно отметить|важно заметить", "that")
_add("know", "необходимо|нужно", "infinitive")
_add("more", "гораздо|намного", "plain",
     "больше меньше выше ниже быстрее медленнее проще сложнее лучше хуже дольше короче")
_add("intensity", "значительно|существенно", "plain",
     "больше меньше повыс сократ увелич снижа уменьш улучш измен влия отлича выше ниже ускор")
_add("difference", "по сравнению с|в сравнении с", "plain", price=1.2)
_add("along", "одновременно с|в одно время с", "plain", price=1.25)
_add("support", "играет важную роль|имеет большое значение", "role")
_add("allow", "даёт возможность|позволяет", "ability")
_add("available", "есть возможность|имеется возможность", "infinitive", price=1.25)


def _adjectives(family, stem_a, stem_b, targets, first=("ый", "ый")):
    # Same case, gender and number. Masculine nominative may have different stress.
    rows = (("ая", "ая"), ("ое", "ое"), ("ые", "ые"), ("ого", "ого"), ("ой", "ой"),
            ("ых", "ых"), ("ому", "ому"), ("ым", "ым"), ("ую", "ую"), ("ыми", "ыми"),
            ("ом", "ом"), ("ою", "ою"))
    for left, right in dict.fromkeys((first, *rows)):
        if left == "ой" and first[0] == "ой" and right != first[1]:
            # Ambiguous основной. Distinguish feminine oblique via the noun.
            guard = "feminine"
        elif first[0] == "ой" and (left, right) == first:
            guard = "masculine"
        else:
            guard = "plain"
        _add("adj_" + family, stem_a + left + "|" + stem_b + right, guard, targets, 1.1)


_adjectives("main", "основн", "главн",
            "причин задач цел цель фактор отличи особенност источник этап преимуществ недостат"
            " вопрос результат функци роль рол компонент признак направлени принцип проблем"
            " иде свойств вывод услови способ элемент критер критерий характеристик", ("ой", "ый"))
_adjectives("various", "разн", "различн",
            "тип вид способ случа ситуаци вариант услови метод подход форм причин част област"
            " этап верси аспект групп стран регион категори класс свойств характеристик пример"
            " материал веществ систем функци компонент задач механизм фактор направлени элемент")
_adjectives("significant", "существенн", "значительн",
            "изменени разниц различи влияни рост увеличени снижени уменьшени вклад улучшени"
            " преимущество сокращени затрат ущерб экономи")
_adjectives("needed", "необходим", "нужн",
            "информаци данн инструмент материал оборудовани документ ресурс сведени компонент"
            " навык услови количеств параметр объём объем файл программ")
_adjectives("simple", "прост", "несложн",
            "способ метод задач упражнени процедур операци пример вычислени действи инструкци",
            ("ой", "ый"))


def _forms(family, left, right, guard, targets="", price=1.1):
    for a, b in zip(left.split(), right.split(), strict=True):
        _add("form_" + family, a + "|" + b, guard, targets, price)


_TOOLS = ("метод инструмент подход способ технологи систем программ алгоритм данн"
          " приложени материал оборудовани средств модел методик формул веществ"
          " устройств техник функци стандарт параметр фильтр процедур правил принцип")
_forms("use", "использовать использует используют использую используем используете используй используйте",
       "применять применяет применяют применяю применяем применяете применяй применяйте",
       "use", _TOOLS)
_forms("use_passive", "используется используются использовалось использовались использовался использовалась",
       "применяется применяются применялось применялись применялся применялась",
       "passive")
_forms("usage", "использование использования использованию использованием использовании",
       "применение применения применению применением применении", "use", _TOOLS)
_forms("show", "показывает показывают показал показала показали показало",
       "демонстрирует демонстрируют продемонстрировал продемонстрировала продемонстрировали продемонстрировало",
       "show", price=1.25)
_forms("consist", "включает включают", "содержит содержат", "contain",
       "информаци данн сведени инструкци компонент элемент описани пример")
_forms("rise", "растёт растут растет выросла выросло выросли вырос",
       "увеличивается увеличиваются увеличивается увеличилась увеличилось увеличились увеличился",
       "scale")
_forms("fall", "снижается снижаются снизилась снизилось снизились снизился",
       "уменьшается уменьшаются уменьшилась уменьшилось уменьшились уменьшился",
       "scale")
_forms("state", "называется называются называют", "именуется именуются именуют", "term", price=1.4)


_INDEX = defaultdict(list)
for _rule in _RULES:
    for _i, _form in enumerate(_rule.forms):
        _INDEX[_form.split()[0].rstrip(",")].append((_form, _i, _rule))

_WORD = re.compile(r"[а-яё]+", re.I)
_PROTECTED = re.compile(
    r"(?ms)```.*?(?:```|\Z)|`[^`\n]*`|«[^»]*»|“[^”]*”|„[^“]*“|\"[^\"\n]*\""
    r"|https?://\S+|www\.\S+|\S+@\S+|\[[^\]\n]+\]\([^)]*\)"
    r"|^[ \t]*(?:[-*#>•]|\d+[.)][ \t])[^\n]*$"
)
_NEGATION = {"не", "ни", "нет", "без", "никак", "разве", "ведь", "лишь", "только"}
_MASC = {"фактор", "источник", "этап", "недостаток", "вопрос", "результат", "компонент",
         "признак", "принцип", "вывод", "способ", "элемент", "критерий", "метод", "пример"}
_SCALE = {"число", "количество", "размер", "объём", "объем", "стоимость", "цена", "скорость",
          "масса", "доля", "расход", "частота", "доход", "объёмы", "объемы", "затраты", "расходы"}
_SHOW = {"опыт", "эксперимент", "исследование", "исследования", "данные", "расчёты", "расчеты",
         "результаты", "наблюдения", "анализ", "статистика", "рисунок", "график", "диаграмма"}


def _context(text, start, end, rule):
    before = text[max(0, start-140):start].rstrip()
    after = text[end:end+160].lstrip()
    initial = not before or before[-1] in ".!?…"
    left = re.search(r"[а-яё]+$", before, re.I)
    prev = left.group().lower() if left else ""
    following = _WORD.match(after)
    nxt = following.group().lower() if following else ""
    if prev in _NEGATION or nxt in {"бы", "ли", "же", "не", "ни"}:
        return False
    if rule.following and (not nxt.startswith(rule.following) or after[:1].isupper()):
        return False
    if after and (after[0].isdigit() or after[0] in "%+−=*/<>"):
        return False
    guard = rule.guard
    if rule.family == "in_fact" and not initial and prev not in {
            "я", "мы", "они", "он", "она", "оно", "ты", "вы", "это", "что", "когда",
            "и", "а", "но", "однако", "если", "хотя"}:
        return False
    if rule.family == "first" and prev in {"встать", "встал", "встали", "встала", "встают",
                                         "поставить", "поставил", "поставили", "направили"}:
        return False
    if rule.family == "addition" and re.search(
            r"\b(?:также|тоже|кроме того|помимо этого)\b", re.split(r"[.!?]", after)[0], re.I):
        return False
    if rule.family == "first" and before.endswith(",") and after.startswith(","):
        return False
    if rule.family == "time" and "сравн" in re.split(r"[.!?]", before.lower())[-1]:
        return False
    if guard == "nominal":
        return initial and nxt.startswith(("может", "могут", "помога", "обеспечива", "позволя",
                                          "применя", "использу", "требу", "зависи", "связан",
                                          "происход", "начина", "занима", "включа", "влия"))
    if guard == "intro":
        return text[end:end+1] == "," and not after.lower().startswith(", что")
    if guard == "start":
        return initial and bool(nxt) and nxt not in {"что", "когда", "ведь", "тоже", "также"}
    if guard == "sequence":
        return (initial or prev in {"а", "и"}) and bool(nxt) and nxt not in {"как", "что", "чтобы"}
    if guard == "cause":
        return before.endswith(",") and bool(nxt) and nxt not in {"так", "такой", "также"}
    if guard == "contrast":
        return ((initial or before.endswith(",")) and bool(nxt) and nxt not in {"и", "даже"}
                and not re.search(r"\bне только\b", re.split(r"[.!?]", before.lower())[-1]))
    if guard == "now":
        return initial and bool(nxt) and nxt not in {"мы", "я", "вы", "же"}
    if guard == "subject":
        return prev in {"я", "мы", "он", "она", "они", "оно", "вы", "это", "ты"} and bool(nxt)
    if guard == "purpose":
        return initial and nxt.endswith(("ть", "ться", "ти")) and bool(re.match(r"[^.!?]+,", after))
    if guard == "that":
        return bool(re.match(r",\s+что\b", after, re.I))
    if guard == "example":
        return initial and nxt in {"можно", "рассмотрим", "возьмём", "возьмем"}
    if guard == "role":
        return bool(re.match(r"(в|при)\s+(процесс|развити|обеспечени|поддержани|формировани|оценке)",
                             after, re.I))
    if guard == "infinitive":
        return (nxt.endswith(("ть", "ться", "ти")) and len(nxt) > 3 and prev not in {"как", "что"}
                and not nxt.endswith(("ость", "есть", "асть", "ность")))
    if guard == "ability":
        return nxt.endswith(("ть", "ться", "ти")) and len(nxt) > 3
    if guard == "masculine":
        return nxt in _MASC
    if guard == "feminine":
        return nxt.endswith(("ы", "и", "е", "ью", "ой")) and nxt not in _MASC
    if guard == "passive":
        if re.search(r"[»”\"](?:\s+[а-яё]+){0,2}$", before, re.I):
            return False
        return nxt in {"для", "в", "во", "при", "как", "чтобы", "с"}
    if guard == "scale":
        return prev in _SCALE
    if guard == "show":
        return prev in _SHOW and bool(re.match(r",\s+что\b", after, re.I))
    if guard == "term":
        return prev in {"это", "так", "также", "иногда"} and bool(nxt) and not after[0].isupper()
    if guard == "contain":
        return nxt not in {"компоненты", "элементы"} or prev in {"состав", "структура", "набор"}
    if guard == "use":
        return not after[0].isupper() and not before.endswith("из-за")
    return True


def lexical_slots(text: str, language="ru") -> list[LexicalSlot]:
    """Nonoverlapping replacement spans in Python string offsets, original included."""
    if language != "ru" or not text:
        return []
    protected = iter(_PROTECTED.finditer(text))
    blocked = next(protected, None)
    slots = []
    cursor = 0
    for word in _WORD.finditer(text):
        start = word.start()
        if start < cursor or (start and (text[start-1].isalnum() or text[start-1] in "_-‑")):
            continue
        while blocked is not None and blocked.end() <= start:
            blocked = next(protected, None)
        if blocked is not None and blocked.start() <= start:
            continue
        candidates = []
        for form, current, rule in _INDEX.get(word.group().lower(), ()):
            end = start + len(form)
            if end > len(text) or (blocked is not None and blocked.start() < end):
                continue
            if end < len(text) and (text[end].isalnum() or text[end] in "_-‑"):
                continue
            original = text[start:end]
            capital = original[0].isupper()
            if original != (form.capitalize() if capital else form):
                continue
            if capital and start:
                previous = text[max(0, start-24):start].rstrip()
                if previous and previous[-1] not in ".!?…":
                    continue
            if not _context(text, start, end, rule):
                continue
            choices = tuple(v.capitalize() if capital else v for v in rule.forms)
            costs = tuple(0.0 if i == current else rule.price + 0.05 * abs(
                v.count(" ")-original.count(" ")) for i, v in enumerate(choices))
            candidates.append(LexicalSlot(start, end, choices, current, costs, rule.family))
        if candidates:
            chosen = max(candidates, key=lambda a: (a.end, len(a.choices)))
            slots.append(chosen)
            cursor = chosen.end
    return slots
