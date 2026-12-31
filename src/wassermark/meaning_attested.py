"""S175 research candidate, excluded from the standard editor.

Construct inflection-sensitive alternatives from the source dependency tree.
The aggregate S154-L frequencies can veto a candidate but cannot certify its
meaning or register. This experiment uses no article IDs or payload bits.
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
import re

from . import meaning_substitute as sub
from .meaning_constructions import _Rule, _children, _feat, _frozen, _number, _role
from .meaning_editor import sentences
from .meaning_forms import _conjugate, _other_antecedent, _nominal
from .meaning_linearize import _topology
from .meaning_dense import _STATIC
from .meaning_provider import _whole
from .meaning_syntax import _TOKEN, _load, _morphology
from .meaning_text import Edit, words


_RUS = re.compile("[а-яё]", re.I)
_MARKUP = re.compile(r"[<>/@\\_`]|^[–—-]")
_FOCUS = frozenset(
    "не ни же лишь только даже еще уже как именно бы пусть почти ведь".split()
)
_END = frozenset(".,!?;:—")
_AUX = {"был", "была", "были", "было"}
_MODAL = frozenset(
    "необходимо сложно трудно невозможно вынуждена вынужден "
    "вынуждены вынуждено готов готовы готова готово".split()
)
_ONSET = frozenset(
    "работать действовать выходить появляться снижаться увеличиваться расти падать "
    "сокращаться уменьшаться возвращаться восстанавливаться поступать заниматься выступать "
    "сотрудничать выпускать строить строиться играть обучать публиковать публиковаться "
    "меняться изменяться развиваться формироваться встречаться преподавать тренироваться "
    "издаваться застраиваться продаваться расширяться печататься".split()
)


def _verbal(t, w, fan, bank):
    """Change modal order or an aspectual verb only with a dependent infinitive."""
    for i, x in enumerate(t[:-2]):
        prev = w[i - 1] if i else ""
        if prev in _FOCUS or t[i].word.isupper() or i and t[i - 1].pos == "PART":
            continue
        if w[i] in _MODAL and w[i + 1] in _AUX or w[i] in _AUX and w[i + 1] in _MODAL:
            root = i + int(w[i] in _AUX)
            aux = i + int(root == i)
            if (
                t[aux].head != root
                or _role(t[aux]) not in {"aux", "cop"}
                or t[i + 2].head != root
                or "VerbForm=Inf" not in t[i + 2].feats
                or any(
                    t[k].pos == "PART" or t[k].word.lower() in _FOCUS for k in fan[root]
                )
                or bank.bi(w[i + 1], w[i]) < 3
            ):
                continue
            if i and prev not in _END and t[i - 1].pos in {"ADP", "SCONJ", "AUX"}:
                continue
            if root == i + 1 and not (
                w[root].startswith("вынужден")
                or w[root] in {"невозможно", "трудно", "сложно"}
            ):
                continue
            yield _Rule(i, i + 2, w[i + 1] + " " + w[i], "modal", 1.0)
        if not (
            x.lemma in {"стать", "начать"}
            and x.pos == "VERB"
            and t[i + 1].rel == "xcomp"
            and "Tense=Past" in x.feats
            and "Mood=Ind" in x.feats
            and t[i + 1].head == i
            and "VerbForm=Inf" in t[i + 1].feats
            and "Aspect=Imp" in t[i + 1].feats
            and t[i + 1].lemma in _ONSET
        ):
            continue
        if any(
            t[k].pos == "PART"
            or t[k].rel in {"conj", "cc", "advcl", "parataxis", "ccomp"}
            for k in fan[i] + fan[i + 1]
        ):
            continue
        if set(w) & {
            "не",
            "бы",
            "заново",
            "вновь",
            "вдруг",
            "опять",
            "наконец",
            "снова",
            "ни",
            "лишь",
            "только",
        }:
            continue
        alt = _conjugate(x.word, x.lemma, "начать" if x.lemma == "стать" else "стать")
        if alt and bank.bi(alt, w[i + 1]):
            yield _Rule(i, i + 1, alt, "onset", 1.35)


_LOCAL_IN = frozenset(
    "дом храм церковь подвал квартира здание замок музей школа магазин поселок посёлок "
    "город деревня казарма комната дворец монастырь кинотеатр склад больница университет "
    "офис зал библиотека ресторан гараж мечеть госпиталь башня павильон сарай "
    "крепость квартал театр штат село сад помещение гостиница лагерь корпус "
    "регион община район переулок тоннель туннель колледж институт архив "
    "собор приход округ провинция столица имение княжество уезд порт городок страна поселение "
    "отделение галерея клуб парк область долина".split()
)
_LOCAL_ON = frozenset(
    "площадка остров стадион площадь станция берег улица побережье набережная колокольня полуостров завод".split()
)
_LOCATORS = frozenset(
    "жить находиться располагаться размещаться пребывать стоять оставаться работать располагать храниться учиться обучаться состояться проходить произойти родиться вырасти провести служить открыться играть заниматься выступать поселиться проживать".split()
)


def _location(t, w, fan, bank):
    """Change only a locative relative with an adjacent place as antecedent."""
    for i, n in enumerate(t[:-3]):
        if (
            n.pos != "NOUN"
            or w[i + 1] != ","
            or n.named
            or "Animacy=Inan" not in n.feats
            or not n.word.islower()
        ):
            continue
        if n.lemma in _LOCAL_IN:
            prep = "в"
        elif n.lemma in _LOCAL_ON:
            prep = "на"
        else:
            continue
        if any(
            t[p].rel in {"appos", "conj", "nummod", "flat"} for p in fan[i]
        ) or n.rel in {"conj", "appos", "flat", "nmod"}:
            continue
        if _other_antecedent(t, i) or any(
            t[z].lemma in {"который", "где"}
            for z in range(len(t))
            if z not in {i + 2, i + 3}
        ):
            continue
        num = _number(n)
        if not num or not _nominal(n):
            continue
        which = (
            "которых" if "plur" in num else "которой" if "femn" in num else "котором"
        )
        if w[i + 2] == "где" and t[i + 2].rel == "advmod":
            cases = {
                "plur"
                if p.tag.number == "plur"
                else "femn"
                if p.tag.gender == "femn"
                else "masc"
                for p in _morphology().parse(n.word)
                if p.is_known
                and p.tag.POS == "NOUN"
                and p.tag.case in {"loct", "loc2", "accs"}
            }
            # Require an unambiguous locative ending independently of the parser.
            expected = {"которых": "plur", "котором": "masc", "которой": "femn"}[which]
            if cases != {expected}:
                continue
            k = i + 2
            alt = prep + " " + which
        elif (
            w[i + 2 : i + 4] == (prep, which)
            and t[i + 3].rel == "obl"
            and t[i + 2].head == i + 3
        ):
            k = i + 3
            alt = "где"
        else:
            continue
        h = t[k].head
        if (
            h <= k
            or t[h].lemma not in _LOCATORS
            or _role(t[h]) != "acl"
            or t[h].head != i
        ):
            continue
        if any(_role(t[p]) in {"conj", "cc"} for p in fan[h]) or w[k + 1] in _END:
            continue
        if bank.bi(alt.split()[-1], w[k + 1]) and (
            alt == "где" or bank.bi(prep, which) > 5
        ):
            yield _Rule(i + 2, k + 1, alt, "place", 1.05)


_COUNTABLE = frozenset(
    "провести сыграть совершить одержать набрать забить завоевать выиграть".split()
)


def _sequences(t, w, fan, bank):
    """Require a countable total or explicit continuation of a series."""
    for i, x in enumerate(t[:-1]):
        next_word = w[i + 1]
        prev = w[i - 1] if i else ""
        if not i and w[i] == "всего" and next_word in {"за", "в", "на"}:
            if not any(
                n.pos == "VERB"
                and n.rel == "root"
                and "Tense=Past" in n.feats
                and n.lemma in _COUNTABLE
                and not any(
                    x.pos == "NUM"
                    or x.lemma in {"один", "два", "три", "пара", "несколько"}
                    for x in t[1:j]
                )
                and any(
                    w[k].isdecimal()
                    and 2 <= len(w[k]) <= 3
                    and _role(t[k]) == "nummod"
                    and t[k].head > k
                    and t[t[k].head].lemma
                    in {
                        "матч",
                        "бой",
                        "вылет",
                        "поединок",
                        "турнир",
                        "игра",
                        "гол",
                        "очко",
                        "победа",
                        "медаль",
                    }
                    for k in range(j + 1, min(len(w), j + 4))
                )
                for j, n in enumerate(t)
            ):
                continue
            if set(w) & _FOCUS or (
                next_word == "за" and w[i + 2 : i + 3] != ("время",)
            ):
                continue
            if bank.bi("сложности", next_word) > 2:
                yield _Rule(i, i + 1, "в общей сложности", "total", 1.2)
        if (
            w[i] == "затем"
            and prev == ","
            and i >= 2
            and w[i - 2].isalpha()
            and next_word in {"в", "к", "на", "из", "по", "с", "у"}
        ):
            if (
                x.head > i
                and t[x.head].rel == "conj"
                and w.count("затем") == 1
                and "," not in w[i + 1 :]
                and "а" not in w
                and "чтобы" not in w
                and bank.bi("затем", next_word) > 5
            ):
                yield _Rule(i, i + 1, "а затем", "next", 1.05)


_REFLEXIVE = {
    "начать": {"деятельность", "служба", "карьера", "работа"},
    "продолжить": {"работа", "служба", "карьера", "деятельность"},
    "завершить": {"карьера", "выступление"},
    "прекратить": {"существование", "деятельность", "работа"},
    "закончить": {"выступление", "карьера"},
    "внести": {"вклад"},
    "вносить": {"вклад"},
    "держать": {"слово"},
    "загладить": {"вина"},
    "исполнять": {"обязанность"},
    "выполнять": {"обязанность", "функция"},
    "проводить": {"время"},
    "провести": {"время"},
    "остановить": {"выбор"},
    "отрицать": {"причастность"},
}


def _own(t, w, fan, bank):
    """Drop redundant reflexives only with a verified direct object."""
    for i, x in enumerate(t[:-2]):
        if not (
            x.pos == "VERB"
            and x.word.isalpha()
            and x.lemma in _REFLEXIVE
            and t[i + 1].lemma == "свой"
            and t[i + 1].rel == "det"
            and t[i + 1].head == i + 2
        ):
            continue
        n = t[i + 2]
        if (
            n.pos != "NOUN"
            or n.rel != "obj"
            or n.head != i
            or n.lemma not in _REFLEXIVE[x.lemma]
            or "Case=Acc" not in n.feats
        ):
            continue
        if (
            i
            and w[i - 1] in _FOCUS
            or any(t[k].pos == "PART" for k in fan[i])
            or fan[i + 1]
        ):
            continue
        if (
            any(_role(t[k]) not in {"det", "punct"} for k in fan[i + 2])
            or i + 3 < len(w)
            and w[i + 3] in {"и", "а", "или", "но"}
        ):
            continue
        if (
            not _nominal(n)
            or _number(n) != _number(t[i + 1])
            or "Case=Acc" not in t[i + 1].feats
            or bank.bi(w[i], w[i + 2]) < 2
        ):
            continue
        if w.count(w[i + 1]) > 1 or set(w) & {
            "чужой",
            "чужие",
            "собственный",
            "собственные",
        }:
            continue
        yield _Rule(i + 1, i + 3, n.word, "own", 1.1)


_BUILDINGS = (
    _STATIC
    | frozenset(
        "постройка котельная филиал сквер мастерская лечебница отделение семинария санаторий база усадьба бар".split()
    )
) - {"население", "регион", "страна", "кафедра", "река", "объект"}
_LANDMARKS = (
    _BUILDINGS
    | _LOCAL_IN
    | _LOCAL_ON
    | frozenset(
        "территория городок здание восток запад юг север центр место окраина".split()
    )
)


def _position(t, w, fan, bank):
    """Require both a stationary subject and an explicit spatial anchor."""
    for i, x in enumerate(t):
        if not (
            x.pos == "VERB"
            and x.lemma in {"находиться", "располагаться"}
            and "VerbForm=Fin" in x.feats
            and "Mood=Ind" in x.feats
        ):
            continue
        subjects = _children(t, i, "nsubj")
        if len(subjects) != 1 or t[subjects[0]].lemma not in _BUILDINGS:
            continue
        n = t[subjects[0]]
        if n.pos != "NOUN" or _feat(n, "Number") != _feat(x, "Number") or n.named:
            continue
        if any(
            t[j].pos == "PART"
            or _role(t[j]) in {"obj", "xcomp", "advcl", "conj", "ccomp"}
            for j in fan[i]
        ):
            continue
        if any(
            t[j].rel == "obl"
            and t[j].lemma
            in {
                "разработка",
                "ведение",
                "распоряжение",
                "владение",
                "стадия",
                "состояние",
                "юрисдикция",
                "сфера",
                "зона",
                "состав",
                "процесс",
                "этап",
                "ремонт",
            }
            for j in fan[i]
        ):
            continue
        if not any(
            w[j] in {"где", "здесь", "там"}
            or (
                t[j].rel == "obl"
                and t[j].lemma in _LANDMARKS
                and any(
                    t[k].rel == "case"
                    and w[k] in {"в", "на", "у", "к", "около", "возле", "между"}
                    for k in fan[j]
                )
            )
            for j in fan[i]
        ):
            continue
        target = "располагаться" if x.lemma == "находиться" else "находиться"
        if target in {z.lemma for z in t}:
            continue
        alt = _conjugate(x.word, x.lemma, target)
        if (
            alt
            and bank.uni(alt) > 10
            and (
                (i and bank.bi(w[i - 1], alt))
                or (i + 1 < len(t) and bank.bi(alt, w[i + 1]))
            )
        ):
            yield _Rule(i, i + 1, alt, "static", 1.25)


_PERIODS = frozenset(
    "война оккупация блокада пандемия эпидемия кризис правление царствование регентство реконструкция реформа перестройка засуха".split()
)
_PROCESSES = frozenset(
    "совещание обсуждение консультация проверка расследование обыск осмотр учение испытание эксперимент допрос переговоры встреча штурм операция бой сражение битва атака наступление экспедиция".split()
)


def _during(t, w, fan, bank):
    """Use a period only for an extended event and a process only for an action."""
    for i, x in enumerate(t[:-2]):
        pair = w[i : i + 2]
        if pair not in {("во", "время"), ("в", "период"), ("в", "ходе")}:
            continue
        if i and (w[i - 1] in _FOCUS or t[i - 1].pos in {"ADP", "PART"}):
            continue
        j = i + 2
        while j < len(t) and t[j].pos == "ADJ" and j < i + 4:
            j += 1
        if (
            j == len(t)
            or t[j].pos != "NOUN"
            or "Case=Gen" not in t[j].feats
            or not t[j].word.islower()
        ):
            continue
        if _children(t, j, "conj") or any(
            t[k].head != j or "Case=Gen" not in t[k].feats for k in range(i + 2, j)
        ):
            continue
        if not (
            x.head == j and t[i + 1].head == i or x.head == i + 1 and t[j].head == i + 1
        ):
            continue
        if t[j].lemma in _PERIODS:
            prep = "в период"
        elif t[j].lemma in _PROCESSES:
            prep = "в ходе"
        else:
            continue
        if pair[0] == "во":
            alt = prep
        elif pair == tuple(prep.split()):
            alt = "во время"
        else:
            continue
        end = alt.split()[-1]
        if bank.bi(end, w[j]) >= 2 and w.count(end) == 0:
            yield _Rule(i, i + 2, alt, "during", 1.3)


def _variants(text, folder, bank):
    from .meaning_native import _protected_blocks

    parser = _load("ru", (folder / "parser").resolve())
    blocked = _protected_blocks(text)
    for off, s in sentences(text):
        if (
            not 10 <= len(s) <= 1500
            or not _RUS.search(s)
            or _MARKUP.search(s)
            or s.endswith(("!", "?"))
        ):
            continue
        tokens = tuple(_TOKEN.finditer(s))
        if not 4 <= len(tokens) <= 130:
            continue
        raw = tuple(k[0] for k in tokens)
        lock = _frozen(raw)
        if lock is None or not (t := parser.parse(raw)):
            continue
        w = tuple(sub._norm(v) for v in raw)
        fan, _ = _topology(t)
        for generate in (_verbal, _sequences, _location, _own, _position, _during):
            for r in generate(t, w, fan, bank):
                if not 0 <= r.a < r.b <= len(t) or lock.intersection(range(r.a, r.b)):
                    continue
                a, b = off + tokens[r.a].start(), off + tokens[r.b - 1].end()
                old = text[a:b]
                if (
                    any(blocked[a:b])
                    or not _whole(text, a, b)
                    or not old[0].isalpha()
                    or not old[-1].isalpha()
                    or old.isupper()
                    or r.a
                    and old[0].isupper()
                    or any(z[0].isupper() for z in raw[r.a + 1 : r.b])
                    or any(x.named or x.pos == "PROPN" for x in t[r.a : r.b])
                    or "  " in old
                    or any(p.isspace() and p != " " for p in old)
                    or words(old) == words(r.output)
                ):
                    continue
                v = r.output
                if old[0].isupper():
                    v = v[0].upper() + v[1:]
                yield Edit(a, b, v, r.cost, "attested-" + r.kind)


def edits(text: str, folder: Path) -> list[Edit]:
    """Collect attested, payload-independent alternatives for the local writer."""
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
    for e in sorted(
        _variants(text, folder, bank), key=lambda e: (e.start, e.end, e.cost, e.text)
    ):
        if e.start - last[e.kind] < 250:
            continue
        last[e.kind] = e.start
        result.append(e)
    return result
