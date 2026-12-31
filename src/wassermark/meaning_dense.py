"""S160. Extra Russian lexical constructions for the writer.

The profile of S154-L supplies local collocation counts. Only specific
syntactic frames license a substitution. Frequency or lexical similarity
alone is insufficient. None of these resources are needed at read time.
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
import re

from . import meaning_substitute as sub
from .meaning_constructions import _change_case, _Rule, _children, _feat, _frozen
from .meaning_editor import sentences
from .meaning_provider import _whole
from .meaning_syntax import _TOKEN, _load, _agreement, _inflect
from .meaning_forms import _conjugate
from .meaning_text import Edit, words


_RUS = re.compile(r"[а-яё]", re.I)
_MARKUP = re.compile(r"[<>/@\\_`]|^[–—-]")
_PUNCT = frozenset(",;:—.!?…")
_SCOPE = frozenset(
    "же даже лишь только именно ни не как кроме всего особенно еще уже почти".split()
)
_DEICTIC = {
    "этот": "данный",
    "эта": "данная",
    "это": "данное",
    "этой": "данной",
    "этом": "данном",
    "этого": "данного",
    "этому": "данному",
    "этим": "данным",
    "эту": "данную",
}
_DEICTIC_BACK = {b: a for a, b in _DEICTIC.items()}
_ANALYTIC = {
    "других": "прочих",
    "другим": "прочим",
    "другие": "прочие",
    "другими": "прочими",
    "прочих": "других",
    "прочим": "другим",
    "прочие": "другие",
    "прочими": "другими",
}
# "данный" can introduce bureaucratic diction. Only allow attested
# combinations in technical, administrative and analytical contexts.
_REFERENCE = frozenset(
    "акт анализ вопрос вариант величина должность закон задача заявление документ изделие "
    "информация исследование конструкция контракт концепция материал мера механизм метод модель "
    "модуль направление оборудование область объект операция орган особенность параметр план "
    "подход показатель положение постановление предложение пример принцип проблема программа "
    "проект процесс пункт раздел регион результат решение система ситуация случай соглашение "
    "способ статья структура схема территория технология тип условие функция характеристика этап".split()
)
_TIME = frozenset(
    "час день век месяц год срок момент неделя утро вечер ночь лето зима сезон раз пора период время".split()
)
_EVENT = frozenset(
    "битва борьба бой сражение война операция экспедиция поездка визит поход путешествие исследование "
    "эксперимент работа строительство подготовка обсуждение переговоры разговор беседа встреча заседание "
    "интервью выступление турнир чемпионат концерт матч игра соревнование тренировка учение "
    "кампания выборы съемка съёмка испытание проверка расследование обыск осмотр съезд конференция "
    "лекция обучение учеба учёба суд слушание восстание революция".split()
)
_COMPLETABLE = _EVENT | frozenset("сезон перерыв служба курс лечение этап семестр смена".split())
_COPULA = {"был": "являлся", "была": "являлась", "было": "являлось", "были": "являлись"}
_COPULA_BACK = {b: a for a, b in _COPULA.items()}


def _adjacent(bank, old, new, head, *, minimum=2, ratio=0.10):
    """Does the target fit this inflected noun in independent prose?"""
    a, b = bank.bi(old, head), bank.bi(new, head)
    return b >= minimum and (b + 0.5) * (bank.uni(old) + 10) >= ratio * (a + 0.5) * (
        bank.uni(new) + 10
    )


_MAIN = {"главный": "основной", "основной": "главный"}
_ABSTRACT = frozenset(
    "аргумент вопрос задача идея источник метод механизм мотив направление нововведение "
    "особенность отличие показатель препятствие преимущество принцип причина проблема "
    "событие способ тема требование условие фактор функция цель этап".split()
)


def _qualifiers(t, w, bank):
    """Restrict the adjective reading to attested abstract collocations.

    In particular, titles, people, sports teams and institutional names
    cannot be changed by this rule.
    """
    for i, x in enumerate(t[:-1]):
        k = i + 1
        if not (
            x.rel == "amod"
            and x.pos == "ADJ"
            and x.head == k
            and x.lemma in _MAIN
            and t[k].pos == "NOUN"
            and t[k].lemma in _ABSTRACT
            and not t[k].named
            and t[k].word.islower()
            and "Animacy=Inan" in t[k].feats
            and "Degree=Pos" in x.feats
            and _feat(x, "Case") == _feat(t[k], "Case")
            and _feat(x, "Number") == _feat(t[k], "Number")
        ):
            continue
        if (
            i
            and w[i - 1] in _SCOPE
            or any(n.head == i for n in t)
            or any(n.head == k and n.rel in {"conj", "appos", "flat", "nummod"} for n in t)
            or sum(n.lemma in _MAIN for n in t) != 1
        ):
            continue
        if params := _agreement(t[k]):
            number, case = params
            value = _inflect(_MAIN[x.lemma], {"ADJF", "nomn"}, {"ADJF"} | number | case)
            if value and _adjacent(bank, w[i], value, w[k], minimum=2, ratio=0.16):
                yield _Rule(i, i + 1, value, "principal", 1.4)


def _determiners(t, w, bank):
    for i, x in enumerate(t[:-1]):
        k = x.head
        word = w[i]
        if (
            k != i + 1
            or x.rel not in ("amod", "det")
            or t[k].pos != "NOUN"
            or "Animacy=Inan" not in t[k].feats
            or _feat(x, "Case") != _feat(t[k], "Case")
            or _feat(x, "Number") != _feat(t[k], "Number")
            or not t[k].word.islower()
            or t[k].named
            or i
            and w[i - 1] in _SCOPE
            or w[k + 1 : k + 2] == ("же",)
        ):
            continue
        if word in _DEICTIC or word in _DEICTIC_BACK:
            if (
                t[k].lemma in _TIME
                or t[k].lemma
                in {"счет", "счёт", "повод", "отношение", "образ", "причина", "честь", "жизнь"}
                or any(n.head == i for n in t)
                or any(z in w[max(0, i - 5) : i] for z in ("тот", "та", "те", "то", "весь"))
            ):
                continue
            if word in {"это", "данное"} and (
                not i
                or t[k].rel == "root"
                or word == "это"
                and x.rel != "det"
                or t[k].head > k
                and (t[k].rel == "obj" or "Case=Acc" in t[k].feats)
                or k + 1 < len(t)
                and "VerbForm=Inf" in t[k + 1].feats
            ):
                continue
            if t[k].lemma == "случай" and w[i - 1 : i] != ("в",):
                continue
            if any(w[k + 1 : k + 2] == (q,) for q in ("вот", "самый", "самая", "самые", "самое")):
                continue
            if word in _DEICTIC:
                if "Number=Plur" in x.feats or t[k].lemma not in _REFERENCE:
                    continue
                new = _DEICTIC[word]
                if not _adjacent(bank, word, new, w[k]):
                    continue
            else:
                new = _DEICTIC_BACK[word]
                # Plural forms can be the noun данные ("data").
                if x.lemma != "данный" or "Number=Plur" in x.feats or bank.bi(new, w[k]) < 2:
                    continue
            yield _Rule(i, i + 1, new, "reference", 1.65)
        if (
            i
            and w[i - 1] == "и"
            and word in _ANALYTIC
            and w[k + 1 : k + 2] != ("как",)
            and "Number=Plur" in t[k].feats
            and t[k].rel == "conj"
        ):
            yield _Rule(i, i + 1, _ANALYTIC[word], "others", 1.55)


def _nominals(t, w, bank):
    """A past copula with a genuine predicative instrumental."""
    for i, x in enumerate(t):
        k = x.head
        if (
            w[i] in _COPULA
            and x.rel == "cop"
            and k >= 0
            and abs(k - i) <= 4
            and (i == 0 or w[i - 1] not in _SCOPE)
        ):
            h = t[k]
            if (
                h.pos not in ("NOUN", "ADJ")
                or h.pos == "ADJ"
                and h.lemma != "один"
                or "Case=Ins" not in h.feats
                or _children(t, k, "case")
                or not h.word.islower()
                or any(n.head == k and n.pos == "PART" for n in t)
                or any(n.pos not in ("ADJ", "NOUN", "DET") for n in t[min(i, k) + 1 : max(i, k)])
            ):
                continue
            new = _COPULA[w[i]]
            if k > i and not _adjacent(bank, w[i], new, w[i + 1], minimum=1):
                continue
            if h.lemma in {
                "сестра",
                "брат",
                "сын",
                "дочь",
                "отец",
                "мать",
                "ребенок",
                "племянник",
                "внук",
                "жена",
                "муж",
                "друг",
                "ошибка",
            }:
                continue
            yield _Rule(i, i + 1, new, "nominal", 1.45)
        if (
            w[i] in _COPULA_BACK
            and x.pos == "VERB"
            and any(
                n.head == i
                and n.rel == "obl"
                and n.pos == "NOUN"
                and "Case=Ins" in n.feats
                and not _children(t, j, "case")
                for j, n in enumerate(t)
            )
        ):
            yield _Rule(i, i + 1, _COPULA_BACK[w[i]], "nominal", 0.95)


_OUTCOMES = frozenset(
    "анализ аудит выборы голосование исследование испытание мониторинг опрос отбор перепись "
    "переговоры проверка референдум ревизия соревнование тестирование турнир экспертиза экзамен".split()
)


def _preps(t, w, bank):
    for i, x in enumerate(t[:-1]):
        k = x.head
        word = w[i]
        prev = w[i - 1] if i else ""
        following = w[i + 1]
        if prev in _SCOPE or following in _PUNCT:
            continue
        if (
            word == "по"
            and following in {"результатам", "итогам"}
            and k == i + 1
            and x.rel == "case"
        ):
            nouns = _children(t, k, "nmod")
            if (
                len(nouns) == 1
                and k < nouns[0] <= k + 3
                and t[nouns[0]].lemma in _OUTCOMES
                and "Case=Gen" in t[nouns[0]].feats
                and not _children(t, nouns[0], "case")
                and not _children(t, k, "conj")
            ):
                new = "итогам" if following == "результатам" else "результатам"
                yield _Rule(k, k + 1, new, "outcome", 1.05)
        if word == "среди" and following in {"них", "которых"} and (not i or prev in {",", ";"}):
            yield _Rule(i, i + 1, "в числе", "among", 1.15)
        if (
            w[i : i + 2] == ("в", "числе")
            and w[i + 2 : i + 3] in {("них",), ("которых",)}
            and (not i or prev in {",", ";"})
        ):
            yield _Rule(i, i + 2, "среди", "among", 1.0)
        if (
            word in ("по", "согласно")
            and k > i
            and k <= i + 3
            and x.rel == "case"
            and "Case=Dat" in t[k].feats
        ):
            if t[k].lemma in {
                "данные",
                "сведение",
                "информация",
                "сообщение",
                "оценка",
                "подсчёт",
                "подсчет",
                "расчёт",
                "расчет",
                "прогноз",
                "свидетельство",
                "отчет",
                "отчёт",
            }:
                if (
                    (not i or prev in {",", ";"})
                    and "," in w[k + 1 : k + 13]
                    and not _children(t, k, "conj")
                ):
                    yield _Rule(i, i + 1, "по" if word == "согласно" else "согласно", "source", 1.1)
            if (
                t[k].lemma
                in {
                    "указ",
                    "приказ",
                    "постановление",
                    "договор",
                    "закон",
                    "решение",
                    "соглашение",
                    "устав",
                    "распоряжение",
                    "инструкция",
                    "план",
                }
                and (not i or prev in {",", ";"})
                and not _children(t, k, "conj")
            ):
                yield _Rule(i, i + 1, "по" if word == "согласно" else "согласно", "source", 1.25)
        if (
            word == "после"
            and x.rel == "case"
            and k > i
            and k <= i + 3
            and "Case=Gen" in t[k].feats
            and not _children(t, k, "conj")
        ):
            if t[k].lemma == "окончание" and k == i + 1 and _children(t, k, "nmod"):
                yield _Rule(i, i + 2, "по окончании", "completion", 1.05)
        if w[i : i + 2] in {("во", "время"), ("в", "ходе")}:
            j = i + 2
            while j < len(t) and t[j].pos in ("DET", "ADJ"):
                j += 1
            if (
                j < len(t)
                and t[j].pos == "NOUN"
                and "Case=Gen" in t[j].feats
                and t[j].lemma in _EVENT
            ):
                yield _Rule(i, i + 2, "в ходе" if word == "во" else "во время", "event", 1.15)
        if (
            word == "с"
            and following == "использованием"
            and i + 2 < len(t)
            and t[i + 2].pos == "NOUN"
            and t[i + 2].lemma in _TOOL
            and "Case=Gen" in t[i + 2].feats
            and "Animacy=Inan" in t[i + 2].feats
        ):
            yield _Rule(i, i + 2, "с помощью", "means", 1.15)
        if w[i : i + 2] == ("в", "результате") and w[i + 2 : i + 3] == ("чего",) and prev == ",":
            yield _Rule(i, i + 2, "вследствие", "consequence", 1.2)
        if word == "вследствие" and following == "чего" and prev == ",":
            yield _Rule(i, i + 1, "в результате", "consequence", 1.0)


def _connectives(t, w, bank):
    for i, x in enumerate(t[:-1]):
        head = x.head
        prev = w[i - 1] if i else ""
        word = w[i]
        following = w[i + 1]
        if not i or prev in _SCOPE or head < 0:
            continue
        if (
            word in ("затем", "потом")
            and x.rel == "advmod"
            and following not in _PUNCT
            and following not in {"чтобы", "же", "и"}
            and t[head].pos == "VERB"
            and "чтобы" not in w
            and prev in ("и", "а", "но", ",", ";")
        ):
            if t[i + 1].pos in {"ADP", "VERB", "AUX", "PRON", "PROPN", "ADV"}:
                yield _Rule(
                    i, i + 1, "затем" if word == "потом" else "после этого", "sequence", 1.25
                )
        if (
            word in ("или", "либо")
            and x.rel == "cc"
            and prev not in _PUNCT
            and following not in _PUNCT
            and following not in _SCOPE
            and t[head].rel == "conj"
        ):
            h = t[head]
            if (
                h.head >= 0
                and t[h.head].pos == h.pos
                and h.pos in {"NOUN", "ADJ", "VERB"}
                and _feat(h, "Case") == _feat(t[h.head], "Case")
                and not set(w)
                & {"иначе", "между", "же", "что", "если", "ли", "не", "ни", "то", "нет"}
                and w.count("или") + w.count("либо") == 1
                and i < head
                and h.head < i
                and "," not in w[h.head : i]
            ):
                yield _Rule(i, i + 1, "либо" if word == "или" else "или", "alternative", 1.5)


_TAKE_PLACE = frozenset(
    "заседание встреча съезд конференция лекция матч поединок бой сражение турнир концерт "
    "соревнование переговоры визит премьера выборы игра праздник фестиваль церемония "
    "инаугурация интронизация презентация "
    "мероприятие выставка спектакль празднование свадьба похороны "
    "парад этап гонка заезд марафон пробег финал полуфинал сессия референдум голосование "
    "диспут собрание демонстрация митинг штурм".split()
)
_STATIC = frozenset(
    "поселок посёлок деревня село город страна поселение население здание дом строение "
    "объект крепость монастырь остров храм церковь собор городок усадьба могила станция аэропорт "
    "порт штаб офис штаб-квартира площадка парк площадь памятник завод предприятие башня "
    "стадион музей озеро гора река квартал регион кафедра лагерь клуб комплекс школа отель склад".split()
)
_TOOL = frozenset(
    "орудие оружие пушка снаряд техника ракета технология инструмент метод прием приём методика "
    "подход алгоритм способ оборудование машина самолет самолёт бомба устройство комплекс система "
    "программа аппарат материал схема код средство препарат раствор вещество "
    "стратегия тактика правило принцип термин выражение обозначение протокол агрегат продукт парашют "
    "механизм модель процедура режим сырье сырьё сплав "
    "сеть платформа компьютер двигатель мотор навык".split()
)
_WORDS = {
    "ежегодно": ("каждый год", "yearly"),
    "незамедлительно": ("немедленно", "immediately"),
    "немедленно": ("незамедлительно", "immediately"),
    "первоначально": ("изначально", "originally"),
    "изначально": ("первоначально", "originally"),
    "впоследствии": ("позднее", "later"),
    "сперва": ("сначала", "before"),
    "ежедневно": ("каждый день", "daily"),
    "еженедельно": ("каждую неделю", "weekly"),
    "ежемесячно": ("каждый месяц", "monthly"),
    "всюду": ("повсюду", "everywhere"),
    "повсюду": ("всюду", "everywhere"),
}
_PHRASES = {
    ("в", "первый", "раз"): ("впервые", "first"),
    ("по", "этой", "причине"): ("поэтому", "reason"),
    ("за", "исключением"): ("кроме", "exception"),
    ("недалеко", "от"): ("неподалеку от", "near"),
    ("неподалеку", "от"): ("недалеко от", "near"),
    ("по", "окончании"): ("по завершении", "finish"),
    ("по", "завершении"): ("по окончании", "finish"),
    ("после", "завершения"): ("после окончания", "finish"),
    ("после", "окончания"): ("после завершения", "finish"),
    ("в", "особенности"): ("особенно", "especially"),
    ("в", "ходе", "которого"): ("во время которого", "event"),
    ("в", "ходе", "которой"): ("во время которой", "event"),
    ("в", "ходе", "которых"): ("во время которых", "event"),
}
_NOUN = {
    "число": "количество",
    "количество": "число",
    "список": "перечень",
    "перечень": "список",
    "длительность": "продолжительность",
    "продолжительность": "длительность",
    "применение": "использование",
    "использование": "применение",
    "строительство": "возведение",
    "возведение": "строительство",
}


def _noun_form(x, target):
    params = _agreement(x)
    if not params:
        return
    number, case = params
    if "sing" not in number:
        return
    if "accs" in case and "inan" in case:
        case = case - {"inan"}
    return _inflect(target, {"NOUN", "sing", "nomn"}, {"NOUN"} | number | case)


_PLACE = _STATIC | frozenset(
    "берег бухта вершина возвышенность восток граница долина запад земля имение край "
    "место местность набережная окраина окрестность переулок побережье подножие "
    "полуостров провинция проспект район равнина север середина склон сторона территория улица "
    "участок холм центр часть юг".split()
)


def _lexical(t, w, bank):
    lemmas = tuple(n.lemma for n in t)
    for i, x in enumerate(t):
        prev = w[i - 1] if i else ""
        following = w[i + 1] if i + 1 < len(t) else ""
        if prev in _SCOPE or not following or not x.word.isalpha():
            continue
        if x.pos == "NOUN" and x.lemma in _NOUN:
            if "Number=Sing" not in x.feats or "Animacy=Inan" not in x.feats:
                continue
            if prev in {"в", "к", "из", "с", "на"} and x.lemma in {"число", "количество"}:
                continue
            deps = _children(t, i, "nmod")
            if len(deps) != 1:
                continue
            j = deps[0]
            if (
                j <= i
                or j > i + 4
                or "Case=Gen" not in t[j].feats
                or t[j].pos != "NOUN"
                or _children(t, j, "case")
            ):
                continue
            if any(z.pos not in {"ADJ", "DET", "VERB"} or z.head != j for z in t[i + 1 : j]):
                continue
            target = _NOUN[x.lemma]
            if target in lemmas or _feat(x, "Case") == "Ins":
                continue
            if x.lemma in {"число", "количество"}:
                if (
                    "Number=Plur" not in t[j].feats
                    or t[j].lemma in {"сутки", "деньги", "средства", "данные", "очки"}
                    or "математический" in lemmas
                    or prev in {"общем", "общего", "общему", "общим"}
                ):
                    continue
            if x.lemma in ("строительство", "возведение") and t[j].lemma not in _STATIC:
                continue
            if x.lemma in ("использование", "применение") and t[j].lemma not in _TOOL:
                continue
            if x.lemma in ("длительность", "продолжительность") and t[j].lemma not in _COMPLETABLE:
                continue
            if x.lemma in ("список", "перечень") and (
                "Number=Plur" not in t[j].feats
                or t[j].named
                or t[j].lemma in {"литература", "наследие", "источник", "книга", "город"}
                or prev in {"в", "из", "по", "черный", "черного"}
            ):
                continue
            if alt := _noun_form(x, target):
                yield _Rule(i, i + 1, alt, "noun-" + target, 1.3)
        if x.pos != "VERB" or "VerbForm=Fin" not in x.feats or "Mood=Imp" in x.feats:
            continue
        if (
            _children(t, i, "advcl")
            or _children(t, i, "ccomp")
            or any(n.head == i and n.pos == "PART" for n in t)
        ):
            continue
        subjects = _children(t, i, "nsubj")
        objects = _children(t, i, "obj")
        target = None
        if (
            x.lemma in ("состояться", "пройти")
            and len(subjects) == 1
            and t[subjects[0]].lemma in _TAKE_PLACE
        ):
            if (
                not objects
                and (
                    x.lemma == "состояться"
                    or any(
                        n.head == i
                        and n.rel == "obl"
                        and (n.pos == "PROPN" or n.lemma in _PLACE or n.lemma in _TIME)
                        for n in t
                    )
                )
                and "с" not in w[i + 1 : i + 3]
                and not _children(t, i, "xcomp")
                and "Tense=Past" in x.feats
                and not any(
                    n.head == i
                    and n.rel == "advmod"
                    and n.lemma
                    not in {"также", "вчера", "ранее", "позднее", "вскоре", "здесь", "там"}
                    for n in t
                )
            ):
                target = "пройти" if x.lemma == "состояться" else "состояться"
        if (
            x.lemma in {"находиться", "располагаться"}
            and len(subjects) == 1
            and t[subjects[0]].lemma in _STATIC
        ):
            if (
                i + 1 < len(t)
                and following
                in {
                    "в",
                    "на",
                    "около",
                    "возле",
                    "между",
                    "недалеко",
                    "близ",
                    "рядом",
                    "у",
                    "к",
                    "неподалеку",
                }
                and len(_children(t, i, "obl")) == 1
                and any(
                    n.head == i and n.rel == "obl" and (n.lemma in _PLACE or n.pos == "PROPN")
                    for n in t
                )
            ):
                target = "находиться" if x.lemma == "располагаться" else "располагаться"
        if (
            x.lemma in {"использовать", "применять"}
            and len(objects) == 1
            and t[objects[0]].lemma in _TOOL
        ):
            if (
                "Tense=Pres" in x.feats
                and "в качестве" not in " ".join(w)
                and "как" not in w
                and not _children(t, i, "xcomp")
            ):
                target = "применять" if x.lemma == "использовать" else "использовать"
        if (
            x.lemma in {"использоваться", "применяться"}
            and len(subjects) == 1
            and t[subjects[0]].lemma in _TOOL
        ):
            if "Tense=Pres" in x.feats and "как" not in w and "качестве" not in w:
                target = "применяться" if x.lemma == "использоваться" else "использоваться"
        if target and target not in lemmas and (v := _conjugate(x.word, x.lemma, target)):
            yield _Rule(i, i + 1, v, "verb-" + target, 1.35)


def _stock(t, w, bank):
    for i, x in enumerate(t):
        prev = w[i - 1] if i else ""
        following = w[i + 1] if i + 1 < len(t) else ""
        if prev in _SCOPE or not following or not x.word.isalpha():
            continue
        if w[i] in _WORDS and x.rel == "advmod" and x.head >= 0 and t[x.head].pos == "VERB":
            target, kind = _WORDS[w[i]]
            if kind == "originally" and "Tense=Past" not in t[x.head].feats:
                continue
            if (
                kind in {"daily", "weekly", "monthly", "yearly"}
                and "Aspect=Imp" not in t[x.head].feats
            ):
                continue
            if kind == "later" and "Tense=Past" not in t[x.head].feats:
                continue
            if w[i] not in w[i + 1 :] and target not in w:
                yield _Rule(i, i + 1, target, kind, 1.25)
        if w[i] == "особенно" and prev == "," and following not in _SCOPE and t[i + 1].pos == "ADP":
            yield _Rule(i, i + 1, "в особенности", "especially", 1.15)
        for size in (2, 3):
            j = i + size
            if j > len(t) or w[i:j] not in _PHRASES:
                continue
            target, kind = _PHRASES[w[i:j]]
            if kind == "finish" and (
                j >= len(t) or t[j].lemma not in _COMPLETABLE or "Case=Gen" not in t[j].feats
            ):
                continue
            if kind == "exception" and (
                "не" in w
                or "ни" in w
                or "все" not in w[:i]
                or j >= len(t)
                or t[j].pos not in {"NOUN", "PROPN"}
                or "Case=Gen" not in t[j].feats
                or prev != ","
            ):
                continue
            if kind == "near":
                if (
                    j >= len(t)
                    or t[j].pos not in ("NOUN", "PROPN")
                    or (t[j].pos == "NOUN" and t[j].lemma not in _PLACE)
                ):
                    continue
            if kind == "reason" and i and prev not in {",", ";"}:
                continue
            if kind == "especially" and (j >= len(t) or t[j].pos != "ADP"):
                continue
            if kind == "event" and prev != ",":
                continue
            yield _Rule(i, j, target, kind, 1.1)


_COUNTRIES = {
    "США": {
        "Gen": "Соединённых Штатов",
        "Loc": "Соединённых Штатах",
        "Ins": "Соединёнными Штатами",
        "Dat": "Соединённым Штатам",
        "Nom": "Соединённые Штаты",
        "Acc": "Соединённые Штаты",
    },
    "СССР": {
        "Gen": "Советского Союза",
        "Loc": "Советском Союзе",
        "Ins": "Советским Союзом",
        "Dat": "Советскому Союзу",
        "Nom": "Советский Союз",
        "Acc": "Советский Союз",
    },
}
_COUNTRY_GEN = frozenset(
    "территория рынок житель жительница гражданин гражданка население экономика сосед граница".split()
)
_MOVE = frozenset(
    "переехать эмигрировать вернуться направиться выехать прибыть отправиться направить перевезти "
    "переезжать уехать поехать отправить попасть приехать привезти выслать переселиться".split()
)
_REST = frozenset(
    "работать жить проживать родиться умереть находиться располагаться существовать действовать "
    "оставаться учиться основать выходить появиться выпускаться состояться проходить произойти".split()
)
_COUNTRY_PREPS = {
    "из": "Gen",
    "от": "Gen",
    "для": "Gen",
    "против": "Gen",
    "между": "Ins",
    "к": "Dat",
    "о": "Loc",
}


def _countries(t, w, bank):
    for i, x in enumerate(t):
        if x.word not in _COUNTRIES or x.head < 0 or x.pos not in {"PROPN", "NOUN"}:
            continue
        if any(x.word == y.word for j, y in enumerate(t) if i != j):
            continue
        prev = w[i - 1] if i else ""
        if i + 1 < len(t) and (
            t[i + 1].word[0].isupper()
            or w[i + 1] in {"«", "(", "№", "имени", "против", "—", "–", "-"}
        ):
            continue
        if i and (
            t[i - 1].word.isupper()
            or t[i - 1].pos in ("DET", "ADJ", "PROPN")
            or w[i - 1] in {"№", "имени", "—", "–", "-"}
        ):
            continue
        if any(y.lemma in {"штат", "союз"} and y.word.istitle() for y in t):
            continue
        if any(n.head == i and n.rel not in ("case", "cc", "punct", "conj") for n in t):
            continue
        h = t[x.head]
        case = None
        if (
            x.rel == "nsubj"
            and h.pos == "VERB"
            and _feat(h, "Number") == ("Plur" if x.word == "США" else "Sing")
            and not _children(t, i, "conj")
        ):
            case = "Nom"
        elif x.rel == "nmod" and h.lemma in _COUNTRY_GEN and x.head == i - 1:
            case = "Gen"
        elif (
            i
            and x.rel in {"obl", "nmod"}
            and t[i - 1].head == i
            and t[i - 1].rel == "case"
            and (i < 2 or t[i - 2].pos != "PROPN" and not t[i - 2].word.isupper())
        ):
            if prev == "в" and h.pos == "VERB" and x.rel == "obl":
                case = "Acc" if h.lemma in _MOVE else ("Loc" if h.lemma in _REST else None)
            elif prev in _COUNTRY_PREPS and (
                i < 2 or t[i - 2].pos != "NOUN" or not t[i - 2].word.istitle()
            ):
                case = _COUNTRY_PREPS[prev]
        if case:
            yield _Rule(i, i + 1, _COUNTRIES[x.word][case], "country", 1.25)


_FAMILY = {"жена": "супруга", "муж": "супруг", "супруг": "муж", "супруга": "жена"}
_SPOUSE_POSSESSIVE = {
    "мой",
    "его",
    "ее",
    "свой",
    "их",
    "наш",
    "ваш",
    "своя",
    "своего",
    "своей",
    "свою",
    "своим",
    "бывший",
    "бывшая",
    "будущий",
    "будущая",
}
_INVENTORY = {
    "двор",
    "дом",
    "житель",
    "человек",
    "семья",
    "хозяйство",
    "избиратель",
    "предприятие",
    "фабрика",
    "завод",
    "село",
    "учащийся",
    "студент",
    "член",
    "сотрудник",
    "рабочий",
    "мужчина",
    "женщина",
    "деревня",
    "поселение",
    "школа",
    "церковь",
    "учреждение",
    "здание",
    "подразделение",
    "единица",
    "филиал",
}
_FINISH = _EVENT | frozenset("проект этап карьера сезон гонка осада".split())
_COUNTS = {"было": "насчитывалось", "насчитывалось": "было"}
_NAMING = {"именоваться": "называться", "называться": "именоваться"}
_STATUS = {
    "увеличиться": "возрасти",
    "возрасти": "увеличиться",
    "увеличиваться": "возрастать",
    "возрастать": "увеличиваться",
}
_METRIC = frozenset(
    "цена численность число количество оборот выручка доход стоимость прибыль расход риск объем объём размер уровень доля показатель продажа производство спрос".split()
)


def _families(t, w, bank):
    lemmas = {x.lemma for x in t}
    for i, x in enumerate(t):
        prev = w[i - 1] if i else ""
        following = w[i + 1] if i + 1 < len(t) else ""
        k = x.head
        if prev in _SCOPE:
            continue
        if (
            x.lemma in _FAMILY
            and x.pos == "NOUN"
            and "Number=Sing" in x.feats
            and "Animacy=Anim" in x.feats
            and x.rel not in {"appos", "flat"}
            and prev != "роль"
        ):
            if (
                not lemmas & {"муж", "супруг"} or not lemmas & {"жена", "супруга"}
            ) and not lemmas & {
                "мужик",
                "государственный",
                "гражданский",
                "ученый",
                "учёный",
                "законный",
                "наука",
                "старуха",
            }:
                if (
                    prev in _SPOUSE_POSSESSIVE
                    or (i + 1 < len(t) and t[i + 1].pos == "PROPN")
                    or x.rel == "nmod"
                    and x.head >= 0
                    and t[x.head].lemma in {"смерть", "гибель", "убийство", "потеря", "болезнь"}
                ):
                    if value := _noun_form(x, _FAMILY[x.lemma]):
                        yield _Rule(i, i + 1, value, "spouse", 1.3)
        if (
            w[i] in _COUNTS
            and i
            and i + 2 < len(t)
            and re.fullmatch(r"[1-9][0-9]{0,5}", following)
            and t[i + 2].lemma in _INVENTORY
        ):
            if (
                x.rel in {"root", "cop"}
                and w[i - 1] not in {"у", "это", "что", "уже", "еще", "не"}
                and "Case=Gen" in t[i + 2].feats
                and any(z in {"в", "на", "среди"} for z in w[max(0, i - 10) : i])
                and not set(w[max(0, i - 5) : i])
                & {"у", "меня", "него", "нее", "них", "нас", "семье", "комнате"}
                and (int(following) % 10 != 1 or int(following) % 100 == 11)
            ):
                yield _Rule(i, i + 1, _COUNTS[w[i]], "inventory", 1.1)
        if (
            w[i : i + 2] == ("в", "количестве")
            and i + 3 < len(t)
            and w[i + 2].isdecimal()
            and w[i + 3] == "человек"
            and i
            and t[i - 1].lemma
            in {
                "отряд",
                "группа",
                "армия",
                "экипаж",
                "команда",
                "гарнизон",
                "подразделение",
                "толпа",
                "делегация",
            }
        ):
            yield _Rule(i, i + 2, "численностью", "size", 0.95)
        if w[i] in {"расположено", "расположен", "расположены", "расположена"} and following in {
            "в",
            "на",
            "у",
            "близ",
            "рядом",
            "недалеко",
            "возле",
            "между",
        }:
            subjs = _children(t, i, "nsubj")
            if (
                i + 2 < len(t)
                and t[i + 2].pos != "PUNCT"
                and x.rel == "root"
                and len(subjs) == 1
                and t[subjs[0]].lemma in _STATIC
                and not _children(t, i, "cop")
                and not _children(t, i, "aux")
                and not _children(t, i, "conj")
                and not any("Tense=Past" in n.feats and n is not x for n in t)
            ):
                alt = "находятся" if w[i] == "расположены" else "находится"
                yield _Rule(i, i + 1, alt, "static", 1.1)
        if (
            x.pos != "VERB"
            or "Voice=Pass" in x.feats
            or not x.word.isalpha()
            or "Mood=Imp" in x.feats
            or "VerbForm=Part" in x.feats
        ):
            continue
        if (
            _children(t, i, "ccomp")
            or _children(t, i, "advcl")
            or _children(t, i, "xcomp")
            or any(n.head == i and n.pos == "PART" for n in t)
        ):
            continue
        subjs = _children(t, i, "nsubj")
        objs = _children(t, i, "obj")
        target = None
        if x.lemma in _NAMING and (
            "VerbForm=Fin" in x.feats
            or "VerbForm=Inf" in x.feats
            and k >= 0
            and t[k].lemma == "стать"
        ):
            if i + 1 < len(t) and (
                following in {"«", '"'}
                or any(
                    z.head == i
                    and "Case=Ins" in z.feats
                    and z.pos == "NOUN"
                    and not _children(t, j, "case")
                    for j, z in enumerate(t)
                )
            ):
                target = _NAMING[x.lemma]
        if (
            x.lemma in _STATUS
            and len(subjs) == 1
            and t[subjs[0]].lemma in _METRIC
            and "VerbForm=Fin" in x.feats
        ):
            if not any(
                z.head == i
                and z.rel == "advmod"
                and z.lemma
                not in {
                    "значительно",
                    "постепенно",
                    "резко",
                    "существенно",
                    "немного",
                    "заметно",
                    "также",
                    "вновь",
                }
                for z in t
            ):
                target = _STATUS[x.lemma]
        if (
            x.lemma in {"закончиться", "завершиться"}
            and len(subjs) == 1
            and t[subjs[0]].lemma in _FINISH
            and "Tense=Past" in x.feats
        ):
            target = "закончиться" if x.lemma == "завершиться" else "завершиться"
        if (
            x.lemma in {"закончить", "завершить"}
            and len(objs) == 1
            and t[objs[0]].lemma in _FINISH
            and "Tense=Past" in x.feats
        ):
            target = "закончить" if x.lemma == "завершить" else "завершить"
        if (
            x.lemma in {"продолжаться", "длиться"}
            and "Tense=Past" in x.feats
            and len(subjs) == 1
            and t[subjs[0]].lemma in _EVENT
            and i + 2 < len(t)
            and t[i + 1].pos == "NUM"
            and t[i + 2].lemma in _TIME
        ):
            target = "длиться" if x.lemma == "продолжаться" else "продолжаться"
        if target and target not in lemmas and (v := _conjugate(x.word, x.lemma, target)):
            yield _Rule(i, i + 1, v, "verb-" + target, 1.3)


_STRETCH = frozenset(
    "век десятилетие год месяц неделя день сутки час минута секунда мгновение время".split()
)
_DEVERBAL = frozenset(
    "создание разработка строительство обсуждение рассмотрение подготовка проведение исполнение "
    "испытание исследование изучение расследование проектирование производство изготовление "
    "освобождение взятие штурм осада оборона защита захват восстановление формирование "
    "реорганизация возведение организация".split()
)
_RANGE_DENOMINATOR = frozenset(
    "число количество объем объём цена стоимость доход зарплата сумма бюджет прибыль уровень площадь выручка капитал".split()
)
_COMPONENTS = frozenset(
    "состав перечень список набор комплекс программа группа издание сборник альбом серия режим "
    "проект курс система пакет коллекция процесс раздел подразделение структура ансамбль здание "
    "предприятие сеть стратегия договор территория музей".split()
)


# "включает" also means switching a device on. Both arguments must
# describe membership or contents, never an instrument being activated.
_CONTENT = frozenset(
    "статья раздел том глава часть подразделение группа организация страна город предприятие "
    "задание тема курс занятие урок лекция доклад игра мини-игра произведение песня рассказ "
    "трек текст материал издание иллюстрация рисунок таблица приложение документ элемент "
    "объект компонент вариант уровень этап стадия мероприятие действие процедура операция "
    "мера направление пункт категория класс тип вид услуга продукт".split()
)


def _gaps(t, w, bank):
    """Use restricted lexical frames for insertions attested in the NMT pairs."""
    for i, x in enumerate(t):
        prev = w[i - 1] if i else ""
        following = w[i + 1] if i + 1 < len(t) else ""
        if prev in _SCOPE:
            continue
        if (
            w[i] == "назад"
            and i
            and t[i - 1].lemma in _STRETCH
            and t[i - 1].lemma not in {"время", "мгновение", "секунда", "минута"}
            and (i >= 2 and t[i - 2].pos == "NUM" or "Number=Sing" in t[i - 1].feats)
            and "тому" not in w
            and not (
                i >= 2 and w[i - 2] in {"на", "в", "за", "через", "каждый", "каждую", "каждое"}
            )
        ):
            yield _Rule(i, i + 1, "тому назад", "ago", 1.35)
        if w[i : i + 2] == ("тому", "назад") and i and t[i - 1].lemma in _STRETCH:
            yield _Rule(i, i + 2, "назад", "ago", 0.95)
        if (
            w[i : i + 5] == ("несмотря", "на", "то", ",", "что")
            and (not i or prev == ",")
            and i + 5 < len(t)
            and t[i + 4].rel == "mark"
        ):
            yield _Rule(i, i + 5, "хотя", "concession", 1.05)
        if (
            w[i] == "с"
            and not i
            and i + 3 < len(t)
            and w[i + 2] == "года"
            and re.fullmatch(r"[12]\d{3}", following)
        ):
            if (
                t[i].rel == "case"
                and t[i].head == i + 2
                and t[i + 2].rel == "obl"
                and t[i + 2].head > i + 2
                and "Aspect=Imp" in t[t[i + 2].head].feats
                and "VerbForm=Fin" in t[t[i + 2].head].feats
                and w[i + 3] not in _PUNCT
                and w[i + 3] not in {"по", "вплоть", "до", "и"}
            ):
                yield _Rule(i, i + 1, "начиная с", "since", 1.5)
        if (
            w[i : i + 2] == ("начиная", "с")
            and i + 3 < len(t)
            and w[i + 3] == "года"
            and re.fullmatch(r"[12]\d{3}", w[i + 2])
            and not i
            and "," not in w[i + 4 : i + 6]
        ):
            yield _Rule(i, i + 2, "с", "since", 1.0)
        if (
            x.lemma == "включать"
            and x.pos == "VERB"
            and "VerbForm=Conv" not in x.feats
            and "Voice=Pass" not in x.feats
            and "Mood=Imp" not in x.feats
        ):
            if (
                w[i + 1 : i + 3] == ("в", "себя")
                and w[i + 3 : i + 4]
                and w[i + 3] not in _PUNCT
                and w[i + 3] != "и"
                and any(_feat(t[j], "Animacy") == "Inan" for j in _children(t, i, "obj"))
            ):
                yield _Rule(i, i + 3, x.word, "components", 1.0)
            elif (
                following
                and following not in _PUNCT
                and following not in {"в", "вновь", "по", "на", "при", "и", "также"}
                and not any(p.head == i and p.rel in {"obl", "advmod", "advcl", "xcomp"} for p in t)
            ):
                subjects = _children(t, i, "nsubj")
                if x.rel == "acl" and x.head >= 0:
                    subjects = [x.head]
                objects = _children(t, i, "obj")
                if (
                    len(subjects) == len(objects) == 1
                    and t[subjects[0]].lemma in _COMPONENTS
                    and t[objects[0]].lemma in _CONTENT
                    and objects[0] > i
                    and "Animacy=Inan" in t[objects[0]].feats
                    and ("Number=Plur" in t[objects[0]].feats or _children(t, objects[0], "conj"))
                ):
                    yield _Rule(i, i + 1, x.word + " в себя", "components", 1.1)
        # A percentage of a whole and a change *by* a percentage carry
        # different information. Require an overt share or receipt.
        if (
            x.word == "%"
            and i >= 2
            and w[i - 1].isdecimal()
            and i + 1 < len(t)
            and t[i - 2].lemma
            in {"составлять", "составить", "получать", "получить", "выплатить", "достигнуть"}
            and t[i - 2].pos == "VERB"
        ):
            j = i + 1 + int(following == "от")
            k = j
            while k < len(t) and k - j < 2 and t[k].pos == "ADJ" and "Case=Gen" in t[k].feats:
                k += 1
            if (
                k < len(t)
                and t[k].lemma in _RANGE_DENOMINATOR
                and "Case=Gen" in t[k].feats
                and not _children(t, k, "conj")
                and not _children(t, k, "acl")
                and t[k].word.islower()
                and "Number=Sing" in t[k].feats
            ):
                yield _Rule(
                    i - 1,
                    j + 1,
                    t[i - 1].word + "% " + ("от " if following != "от" else "") + t[j].word,
                    "ratio",
                    1.25,
                )
        if (
            w[i] == "при"
            and i + 1 < len(t)
            and t[i + 1].lemma in _DEVERBAL
            and x.rel == "case"
            and x.head == i + 1
            and t[i + 1].rel == "obl"
            and t[i + 1].head >= 0
        ):
            verb = t[t[i + 1].head]
            if (
                (verb.pos == "VERB" or "Variant=Short" in verb.feats)
                and "Tense=Past" in verb.feats
                and "Case=Loc" in t[i + 1].feats
                and "бы" not in w
                and "если" not in w
                and _children(t, i + 1, "nmod")
                and not _children(t, i + 1, "conj")
                and not _children(t, i + 1, "acl")
            ):
                if new := _change_case(t[i + 1], "gent"):
                    yield _Rule(i, i + 2, "в ходе " + new, "during", 1.2)
        if (
            w[i] in {"через", "спустя"}
            and i + 1 < len(t)
            and prev not in {"каждый", "каждую", "каждое", "раз"}
            and x.rel == "case"
            and x.head > i
            and x.head <= i + 3
            and t[x.head].lemma in _STRETCH
        ):
            h = t[x.head]
            if (
                h.head < 0
                or t[h.head].pos != "VERB"
                or "Tense=Past" not in t[h.head].feats
                or "Aspect=Perf" not in t[h.head].feats
            ):
                continue
            if (
                h.rel == "obl"
                and "Number=Sing" in h.feats
                and not _children(t, x.head, "conj")
                and not _children(t, x.head, "nmod")
                and (
                    x.head == i + 1
                    or x.head == i + 2
                    and following == "некоторое"
                    and h.lemma == "время"
                )
            ):
                yield _Rule(i, i + 1, "спустя" if w[i] == "через" else "через", "elapsed", 1.05)


def _rules(t, bank):
    w = tuple(sub._norm(n.word) for n in t)
    for rule in (
        _qualifiers,
        _determiners,
        _nominals,
        _preps,
        _connectives,
        _lexical,
        _stock,
        _countries,
        _families,
        _gaps,
    ):
        yield from rule(t, w, bank)


def _variants(text, folder, bank):
    from .meaning_native import _protected_blocks

    parser = _load("ru", (folder / "parser").resolve())
    blocked = _protected_blocks(text)
    for off, s in sentences(text):
        if (
            not 10 <= len(s) <= 1500
            or not _RUS.search(s)
            or _MARKUP.search(s)
            or s.endswith(("?", "!"))
        ):
            continue
        spans = tuple(_TOKEN.finditer(s))
        if not 4 <= len(spans) <= 130:
            continue
        raw = tuple(m[0] for m in spans)
        lock = _frozen(raw)
        if lock is None:
            continue
        t = parser.parse(raw)
        if not t:
            continue
        for r in _rules(t, bank):
            if r.a < 0 or r.b > len(t) or r.a >= r.b or lock.intersection(range(r.a, r.b)):
                continue
            a, b = off + spans[r.a].start(), off + spans[r.b - 1].end()
            v = r.output
            old = text[a:b]
            if (
                any(blocked[a:b])
                or not _whole(text, a, b)
                or not old[0].isalnum()
                or not old[-1].isalnum()
                or r.kind != "country"
                and (
                    len(old) > 1
                    and old.isupper()
                    or r.a
                    and old[0].isupper()
                    or any(z.word[0].isupper() for z in t[r.a + 1 : r.b])
                )
                or words(old) == words(v)
                or any(z in old for z in "\n\r\t")
            ):
                continue
            if (
                r.a
                and t[r.a - 1].pos == "ADP"
                and r.kind
                in {
                    "daily",
                    "weekly",
                    "monthly",
                    "yearly",
                    "before",
                    "originally",
                    "later",
                    "immediately",
                    "everywhere",
                }
            ):
                continue
            if r.kind == "ratio":
                # Keep the number, percent sign and both original gaps.
                left, sep, right = old.partition("%")
                if (
                    not sep
                    or not re.fullmatch(r"[0-9]+ ?", left)
                    or not re.fullmatch(r" (?:от )?[а-яё-]+", right)
                ):
                    continue
                v = left + "%" + (right[3:] if right.startswith(" от ") else " от" + right)
            elif any(z.isspace() and z != " " for z in old) or "  " in old:
                continue
            if not r.a and old[0].isupper():
                v = v[0].upper() + v[1:]
            yield Edit(a, b, v, r.cost, "dense-" + r.kind)


_DISTANCE = {
    "dense-country": 2200,
    "dense-inventory": 900,
    "dense-reference": 2350,
    "dense-nominal": 1600,
    "dense-principal": 1050,
}
_ECHO = {
    "dense-country": re.compile(r"\b(?:соедин[её]нн\w+ штат\w*|советск\w+ союз\w*)\b", re.I),
    "dense-reference": re.compile(r"\b(?:данн\w+|дан[аыо]?)\b", re.I),
    "dense-nominal": re.compile(r"\bявля\w+\b", re.I),
}


def edits(text: str, folder: Path) -> list[Edit]:
    """Collect Russian alternatives using only local resources and the article."""
    folder = Path(folder)
    if (
        not text
        or not _RUS.search(text)
        or not (folder / sub.FILE).is_file()
        or not (folder / "parser" / "russian-syntagrus.udpipe").is_file()
    ):
        return []
    bank = sub._load(folder)
    result = []
    last = defaultdict(lambda: -10000)
    # Limit introductions of two formal constructions even when their
    # occurrences are separated by long paragraphs.
    budget = max(1, len(words(text)) // 425)
    remaining = {key: budget for key in ("dense-reference", "dense-nominal")}
    for e in sorted(_variants(text, folder, bank), key=lambda e: (e.start, e.end, e.cost, e.text)):
        if e.start - last[e.kind] < _DISTANCE.get(e.kind, 600):
            continue
        echo = _ECHO.get(e.kind)
        if echo and echo.match(e.text):
            radius = 900 if e.kind == "dense-country" else 280
            if echo.search(text[max(0, e.start - radius) : e.start]) or echo.search(
                text[e.end : e.end + radius]
            ):
                continue
            if e.kind in remaining:
                if not remaining[e.kind]:
                    continue
                remaining[e.kind] -= 1
        elif e.kind not in _ECHO:
            # Follow a cross-sentence echo farther than the writer's
            # 14-token risk penalty. Only newly introduced words count.
            added = set(words(e.text)) - set(words(text[e.start : e.end]))
            terms = {w for w in added if w.isalpha() and len(w) >= 5}
            if terms and terms.intersection(
                words(text[max(0, e.start - 350) : e.start] + " " + text[e.end : e.end + 350])
            ):
                continue
        result.append(e)
        last[e.kind] = e.start
    return result
