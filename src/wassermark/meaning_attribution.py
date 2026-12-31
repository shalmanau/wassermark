"""Russian source, reporting and discourse constructions for a local writer.

Keep the words of the speaker frozen. An opinion remains an opinion, a report
keeps its verb, and an office holder never gains or loses the former status.
"""

from __future__ import annotations

from functools import partial
from pathlib import Path
import re

from .meaning_constructions import _Rule, _feat, _frozen
from .meaning_editor import sentences
from .meaning_linearize import _topology
from .meaning_native import _protected_blocks
from .meaning_syntax import _TOKEN, _agreement, _inflect, _load, _morphology
from .meaning_text import Edit

_TRIGGER = re.compile(
    r"(?i)\b(?:(?:ген|зам|глав|гос|соц|премьер|зарплат|заработн)[а-яё-]*|"
    r"сми|экс-[а-яё]+|бывш[а-яё]+|мнению|кстати|слову|всего|"
    r"если|этого|минимум|мере|словами|сравнению|сравнении|имеется|имеются|есть|того|тому|что|как|"
    r"примерно|около|порядка|приблизительно|более|менее|свыше)\b"
)

# Only public offices and professional positions whose normal form has a
# predictable gender. Глава can be masculine or feminine, or a book chapter.
_POSTS = frozenset(
    "президент премьер министр депутат губернатор мэр сенатор канцлер посол "
    "госсекретарь советник помощник спикер председатель руководитель директор "
    "замминистра прокурор тренер".split()
)
_TITLES = _POSTS | frozenset(
    "глава гендиректор замдиректора премьер-министр заместитель заммэра зампред секретарь "
    "автор историк обозреватель экономист политолог журналист аналитик эксперт "
    "профессор представитель редактор исследователь корреспондент адвокат "
    "писатель критик начальник вице-президент дипломат "
    "комментатор политик переводчик".split()
)
_NAME = re.compile(r"[А-ЯЁ][а-яё]{1,34}(?:-[А-ЯЁ][а-яё]+)?")
_PAIR = re.compile(rf"\b{_NAME.pattern} {_NAME.pattern}\b")
_POSSESSIVE = frozenset({"его", "её", "ее", "их"})
_REPORT = frozenset(
    "заявить заявлять сообщить сообщать сообщаться объявить объявлять "
    "рассказывать рассказать предупредить предупреждать напомнить напоминать "
    "говорить говориться сказать писать написать упомянуть упоминать "
    "свидетельствовать".split()
)
_PARENTHETICAL = _REPORT | frozenset(
    "отмечать отметить считать утверждать указывать пояснять пояснить полагать подчеркнуть подчеркивать".split()
)
_FRAMES = {
    "рассчитывать": ("на", "то"),
    "сетовать": ("на", "то"),
    "настаивать": ("на", "том"),
    "согласиться": ("с", "тем"),
    "соглашаться": ("с", "тем"),
    "сомневаться": ("в", "том"),
}
_NOMINAL = {
    "надежда": ("на", "то"),
    "уверенность": ("в", "том"),
    "предположение": ("о", "том"),
    "слух": ("о", "том"),
    "вывод": ("о", "том"),
}
_SCOPE = frozenset(
    "не ни лишь только же бы даже якобы будто именно вовсе разве вряд".split()
)


def _posts(t, w):
    """Expand a title using the noun's existing gender, case and number."""
    for i, n in enumerate(t):
        short = w[i].startswith("экс-")
        if not short and not (
            n.lemma == "бывший"
            and n.pos == "ADJ"
            and n.rel == "amod"
            and i + 1 < len(t)
            and n.head == i + 1
        ):
            continue
        j = i if short else i + 1
        title = t[j]
        if (
            title.pos != "NOUN"
            or _feat(title, "Animacy") != "Anim"
            or _feat(title, "Gender") != "Masc"
            or _feat(title, "Number") != "Sing"
            or not short
            and not title.word.islower()
            or short
            and not title.word[1:].islower()
            or i
            and w[i - 1]
            in {
                "не",
                "оба",
                "и",
                "его",
                "ее",
                "её",
                "их",
                "свой",
                "как",
                "уже",
                "ещё",
                "еще",
                "ныне",
            }
            or any(u.head == j and u.rel in {"conj", "nummod", "det"} for u in t)
        ):
            continue
        word = w[j].removeprefix("экс-")
        if title.lemma.removeprefix("экс-") not in _POSTS or not re.fullmatch(
            "[а-яё]+", word
        ):
            continue
        agreement = _agreement(title)
        if not agreement:
            continue
        tags = agreement[0] | agreement[1]
        if not any(
            p.is_known
            and p.normal_form in _POSTS
            and {"NOUN", "anim", *tags} <= p.tag.grammemes
            for p in _morphology().parse(word)
        ):
            continue
        adjective = _inflect("бывший", {"ADJF", "nomn"}, {"ADJF", *tags})
        if not adjective:
            continue
        if short:
            yield _Rule(i, i + 1, adjective + " " + word, "former", 0.9)
        elif w[i] == adjective:
            yield _Rule(i, i + 2, "экс-" + word, "former", 1.1)


# The short words are common nouns, not names of agencies. Only contract
# phrases whose short form is neutral in contemporary newspaper prose.
_COMPOUNDS = {
    "гендиректор": ("генеральный", "директор"),
    "генпрокурор": ("генеральный", "прокурор"),
    "генсек": ("генеральный", "секретарь"),
    "госсекретарь": ("государственный", "секретарь"),
    "главред": ("главный", "редактор"),
    "главврач": ("главный", "врач"),
    "главбух": ("главный", "бухгалтер"),
    "зарплата": ("заработный", "плата"),
    "господдержка": ("государственный", "поддержка"),
    "госпомощь": ("государственный", "помощь"),
    "госбюджет": ("государственный", "бюджет"),
    "госдолг": ("государственный", "долг"),
    "госзаимствование": ("государственный", "заимствование"),
    "соцподдержка": ("социальный", "поддержка"),
    "соцконтракт": ("социальный", "контракт"),
    "соцсеть": ("социальный", "сеть"),
}
_SHORTEN = {
    _COMPOUNDS[k]: k for k in ("гендиректор", "зарплата", "господдержка", "госбюджет")
}
_DEPUTY = {
    "замдиректора": "директора",
    "замминистра": "министра",
    "заммэра": "мэра",
    "замглавы": "главы",
}
_GOVERNMENT = re.compile(
    r"(?i)\b(?:премьер-министр[а-яё]*|правительств[а-яё]*|кабмин[а-яё]*)\b"
)
_STAGE = re.compile(r"(?i)\b(?:балет|сцен|театр|артист|танцов|спектакл|опер)[а-яё]*\b")


def _compounds(t, w, government):
    """Expand a compound into a complete, agreeing nominal phrase."""
    for i, n in enumerate(t):
        if (
            n.pos != "NOUN"
            or n.head < 0
            or n.rel not in {"nsubj", "nsubj:pass", "obj", "nmod", "obl", "iobj"}
            or i
            and w[i - 1] in _SCOPE
            or any(u.head == i and u.rel in {"conj", "nummod", "nummod:gov"} for u in t)
        ):
            continue
        if n.rel.startswith("nsubj") and _feat(n, "Case") != "Nom":
            continue
        agreement = _agreement(n)
        if not agreement:
            continue
        tags = agreement[0] | agreement[1]
        if n.word == "СМИ" and "plur" in tags:
            # The abbreviation is indeclinable. Demand independent evidence
            # for the case of the expanded noun, avoiding a nearby echo.
            if any(z.lemma in {"средство", "информация"} for z in t):
                continue
            if (
                n.rel == "nsubj"
                and "nomn" in tags
                and n.head == i + 1
                and _feat(t[n.head], "Number") == "Plur"
                and t[n.head].pos == "VERB"
            ):
                form = "средства"
            elif (
                n.rel == "nmod"
                and "gent" in tags
                and t[n.head].lemma in {"ряд", "большинство", "представитель"}
            ):
                form = "средств"
            elif "loct" in tags and any(
                z.head == i and z.rel == "case" and z.word.lower() == "в" for z in t
            ):
                form = "средствах"
            else:
                continue
            yield _Rule(i, i + 1, form + " массовой информации", "media", 1.16)
            continue
        if w[i] in _DEPUTY:
            # These words do not decline. Restrict expansion to an overt
            # nominative subject with a singular finite predicate.
            pred = t[n.head]
            if (
                n.rel == "nsubj"
                and {"sing", "masc", "nomn"} <= tags
                and _feat(n, "Animacy") == "Anim"
                and pred.pos == "VERB"
                and "VerbForm=Fin" in pred.feats
                and _feat(pred, "Number") == "Sing"
            ):
                yield _Rule(i, i + 1, "заместитель " + _DEPUTY[w[i]], "deputy", 0.9)
            continue
        if n.lemma in {"премьер", "премьер-министр"}:
            # Премьер can be a principal dancer. Keep explicit job titles
            # in references to an official position.
            if (
                not government
                or _feat(n, "Animacy") != "Anim"
                or not {"sing", "masc"} <= tags
                or t[n.head].lemma in {"должность", "пост", "звание"}
                or _STAGE.search(" ".join(w))
                or _inflect(n.lemma, {"NOUN", "nomn"}, {"NOUN", *tags}) != w[i]
            ):
                continue
            other = "премьер" if n.lemma == "премьер-министр" else "премьер-министр"
            if alt := _inflect(other, {"NOUN", "nomn"}, {"NOUN", *tags}):
                yield _Rule(i, i + 1, alt, "premier", 1.0)
            continue
        pair = _COMPOUNDS.get(n.lemma)
        short = _SHORTEN.get((t[i - 1].lemma, n.lemma)) if i else None
        if not pair and not short:
            continue
        if not pair:
            adj = t[i - 1]
            if (
                adj.head != i
                or adj.rel != "amod"
                or adj.pos != "ADJ"
                or _agreement(adj) != agreement
                or not n.word.islower()
                or t[n.head].lemma
                in {
                    "заместитель",
                    "должность",
                    "пост",
                    "обязанность",
                    "кандидат",
                    "помощник",
                }
                or any(z.head == i - 1 for z in t)
            ):
                continue
            pair = _COMPOUNDS[short]
        adjective, head = pair
        if head == "плата" and (
            "plur" in tags
            or any(
                z.rel == "amod" and z.head == i and z.lemma != "заработный" for z in t
            )
        ):
            continue
        if any(z.lemma == adjective for z in t[max(0, i - 5) : i - int(bool(short))]):
            continue
        a = _inflect(adjective, {"ADJF", "nomn"}, {"ADJF", *tags})
        b = _inflect(head, {"NOUN", "nomn"}, {"NOUN", *tags})
        if not a or not b:
            continue
        if short:
            if w[i - 1 : i + 1] == (a, b) and (
                out := _inflect(short, {"NOUN", "nomn"}, {"NOUN", *tags})
            ):
                yield _Rule(i - 1, i + 1, out, "compound", 1.03)
        else:
            # Even for out-of-vocabulary compounds, the head noun and
            # the entire case ending must be verified by morphology.
            if n.lemma.endswith(head):
                good = n.lemma[: -len(head)] + b == w[i]
            else:
                good = _inflect(n.lemma, {"NOUN", "nomn"}, {"NOUN", *tags}) == w[i]
            if good:
                yield _Rule(i, i + 1, a + " " + b, "compound", 0.93)


def _titles(t, w):
    """Move a complete job title after a two-part name without moving the verb."""
    _, spans = _topology(t)
    for i, n in enumerate(t[:-2]):
        h = n.head
        if (
            n.rel != "appos"
            or h < 0
            or spans[i] != (i, i + 2)
            or t[i + 1].rel != "flat:name"
            or t[i + 1].head != i
            or any(
                u.pos != "PROPN"
                or not _NAME.fullmatch(u.word)
                or _feat(u, "Case") != "Nom"
                for u in t[i : i + 2]
            )
        ):
            continue
        office = t[h]
        pred = office.head
        if (
            not spans[h]
            or office.lemma not in _TITLES
            or office.rel != "nsubj"
            or _feat(office, "Animacy") != "Anim"
            or _feat(office, "Case") != "Nom"
            or _feat(office, "Number") != "Sing"
            or pred < 0
            or t[pred].pos != "VERB"
            or "VerbForm=Fin" not in t[pred].feats
            or _feat(t[pred], "Number") != "Sing"
        ):
            continue
        a, b = spans[h]
        if b != i + 2 or not (2 <= i - a <= 8) or h >= i or b >= len(t):
            continue
        if a and (
            t[a - 1].pos in {"ADJ", "PART", "DET", "ADP", "NUM", "CCONJ"}
            or w[a - 1] in _SCOPE
        ):
            continue
        if not a and not t[a].word.istitle() or a and not t[a].word.islower():
            continue
        if any(
            u.pos not in {"NOUN", "PROPN", "ADJ", "ADP"}
            or u.rel not in {"nsubj", "amod", "nmod", "flat:foreign", "case"}
            for u in t[a:i]
        ):
            continue
        if any(u.rel != "amod" or u.head != h for u in t[a:h]):
            continue
        if any(u.rel == "nmod" and _feat(u, "Case") == "Nom" for u in t[h + 1 : i]):
            continue
        title = " ".join((w[a], *(u.word for u in t[a + 1 : i])))
        name = f"{n.word} {t[i + 1].word}"
        if pred < a and w[b] == "." and b == len(t) - 1:
            yield _Rule(a, b, name + ", " + title, "title", 1.24)
        if b <= pred <= b + 3 and all(
            u.pos in {"ADP", "NOUN", "ADV"} for u in t[b:pred]
        ):
            if t[b].word.islower() and w[b] not in _SCOPE:
                yield _Rule(
                    a, b + 1, name + ", " + title + ", " + t[b].word, "title", 1.38
                )


def _opinion(t, w):
    """Require a detached phrase with a named or explicit possessor."""
    for i, n in enumerate(t):
        if i and w[i - 1] not in {",", ";"} or n.rel != "case":
            continue
        if w[i] == "по" and i + 3 < len(t) and w[i + 1] in _POSSESSIVE:
            who = t[i + 1].word
            if (
                t[i + 1].rel != "det"
                or t[i + 1].head != i + 2
                or n.head != i + 2
                or t[i + 2].rel != "parataxis"
                or not who.islower()
            ):
                continue
            if (
                w[i + 2 : i + 4] == ("мнению", ",")
                and i + 4 < len(w)
                and t[i + 4].rel != "acl"
                and w[i + 4] != "речь"
            ):
                yield _Rule(i, i + 3, f"на {who} взгляд", "view", 0.9)
                yield _Rule(i, i + 3, f"с {who} точки зрения", "view", 1.05)
            continue
        if (
            w[i : i + 2] != ("по", "мнению")
            or n.head != i + 1
            or t[i + 1].rel != "parataxis"
        ):
            continue
        end = next((k for k in range(i + 2, min(len(t), i + 10)) if w[k] == ","), None)
        if not end or end == i + 2 or w[end + 1 : end + 2] == ("речь",):
            continue
        src = t[i + 2 : end]
        if all(u.pos in {"ADJ", "NOUN", "PROPN"} for u in src) and any(
            u.rel == "nmod" and u.head == i + 1 and _feat(u, "Case") == "Gen"
            for u in src
        ):
            yield _Rule(i, i + 2, "с точки зрения", "view", 1.1)


def _place_after(t, w, spans, cut, root):
    """Move a detached source after one complete location or calendar phrase."""
    x = cut + 1
    if (
        x + 2 >= len(t)
        or w[x] not in {"в", "во", "на"}
        or t[x].rel != "case"
        or not x < t[x].head < root
        or t[root].rel != "root"
        or t[root].pos != "VERB"
        or "VerbForm=Fin" not in t[root].feats
    ):
        return
    k = t[x].head
    if t[k].head != root or t[k].rel != "obl" or not spans[k]:
        return
    a, b = spans[k]
    if (
        a != x
        or b > root
        or b - a > 4
        or _feat(t[k], "Case") != "Loc"
        or any(
            z.pos not in {"NUM", "NOUN", "PROPN", "ADJ", "DET"} for z in t[x + 1 : b]
        )
        or w[b] in _SCOPE
        or not t[b].word.isalpha()
        or any(z.rel == "conj" and z.head == root for z in t)
    ):
        return
    place = " ".join(z.word for z in t[x:b])
    source = " ".join([w[0], *(z.word for z in t[1:cut])])
    yield _Rule(0, b + 1, place + ", " + source + ", " + t[b].word, "position", 1.24)


def _intro(t, w):
    if len(t) < 6:
        return
    if w[0] == "по" and t[0].head in {1, 2}:
        k = t[0].head
        if (
            w[k]
            not in {
                "словам",
                "данным",
                "сведениям",
                "оценкам",
                "подсчётам",
                "подсчетам",
            }
            or t[k].rel != "parataxis"
        ):
            return
        if k == 2 and (w[1] not in _POSSESSIVE or t[1].head != k):
            return
        _, spans = _topology(t)
        if not spans[k] or spans[k][0] != 0:
            return
        cut = spans[k][1]
        if w[cut - 1] == ",":
            cut -= 1
        if (
            not 3 <= cut <= 6
            or cut >= len(t)
            or w[cut] != ","
            or any(z.pos not in {"ADJ", "PROPN", "NOUN"} for z in t[k + 1 : cut])
            or k == 1
            and not any(
                z.head == k and _feat(z, "Case") == "Gen" for z in t[k + 1 : cut]
            )
        ):
            return
        yield from _place_after(t, w, spans, cut, t[k].head)
        return
    # In a short impersonal report the source, tense and verb can all be
    # retained when the reporting clause becomes parenthetical.
    i = 2 if w[0] == "в" and t[0].head == 1 and t[1].head == 2 else 0
    if (
        t[i].rel != "root"
        or t[i].pos != "VERB"
        or w[i]
        not in {
            "сообщается",
            "сообщалось",
            "отмечается",
            "отмечалось",
            "говорится",
            "говорилось",
        }
        or w[i + 1 : i + 3] != (",", "что")
        or not t[i + 3].word.isalpha()
        or not _proposition(t, i + 2)
    ):
        return
    sub = t[t[i + 2].head]
    if sub.rel != "ccomp" or sub.head != i:
        return
    if i:
        if (
            t[1].lemma
            not in {
                "доклад",
                "издание",
                "документ",
                "отчёт",
                "отчет",
                "письмо",
                "заявление",
                "сообщение",
                "публикация",
                "статья",
            }
            or t[1].rel != "obl"
            or not t[1].word.islower()
        ):
            return
    elif w[0] in {"говорится", "говорилось"}:
        return
    source = " в " + t[1].word if i else ""
    yield _Rule(
        0, i + 4, "как " + w[i] + source + ", " + t[i + 3].word, "impersonal", 1.05
    )


def _reporting(t, w):
    """Keep the reporting verb and its complete subject together."""
    fan, spans = _topology(t)
    for i, v in enumerate(t):
        if (
            v.rel != "parataxis"
            or v.lemma not in _PARENTHETICAL
            or v.pos != "VERB"
            or "Mood=Ind" not in v.feats
            or v.head < 0
            or t[v.head].rel != "root"
            or not spans[i]
        ):
            continue
        a, b = spans[i]
        while a < i and w[a] == ",":
            a += 1
        while b > i + 1 and w[b - 1] in {",", "."}:
            b -= 1
        if not (i + 1 < b < len(t) and b - i <= 7 and w[b] in {",", "."}):
            continue
        if any(u.pos not in {"NOUN", "PROPN", "ADJ", "PRON"} for u in t[i + 1 : b]):
            continue
        # A foreign masthead is sometimes attached as a sequence of
        # flat:foreign dependents. It cannot be mistaken for an object here.
        nominal = any(
            t[k].rel == "nsubj"
            and (
                _feat(t[k], "Case") == "Nom"
                or re.fullmatch("[A-Z][A-Za-z]+", t[k].word)
            )
            and spans[k] == (i + 1, b)
            for k in fan[i]
        )
        foreign = all(
            t[k].head == i
            and t[k].rel == "flat:foreign"
            and re.fullmatch("[A-Z][A-Za-z]+", t[k].word)
            for k in range(i + 1, b)
        )
        if not (nominal or foreign) or t[i + 1].pos == "PRON":
            continue
        if a == i and i > 2 and w[i - 1] == "," and v.head < i - 1:
            if (
                w[b] == "."
                and b != len(t) - 1
                or t[v.head].lemma in _PARENTHETICAL
                or set(w[:i])
                & {
                    "так",
                    "такой",
                    "такая",
                    "столь",
                    "как",
                    "чем",
                    "то",
                    "словно",
                    "будто",
                    "именно",
                    "только",
                }
                or any(z.pos == "PUNCT" and z.word != "," for z in t[:i])
                or any(z.pos == "SCONJ" for z in t[:i])
                or sum("VerbForm=Fin" in z.feats for z in t[:i]) > 1
                or any(z.rel == "parataxis" for z in t[:i])
                or w[0] in {"сколько", "когда", "что", "где", "почему", "зачем"}
                or w[i - 2] in {"не", "и", "а", "но"}
            ):
                continue
            yield _Rule(i, i + 1, "как " + v.word, "report", 1.3)
        if not (i == 1 and not a and w[0] == "как" and t[0].head == i and w[b] == ","):
            continue
        h = v.head
        yield from _place_after(t, w, spans, b, h)
        if t[h].pos != "VERB" or "VerbForm=Fin" not in t[h].feats:
            continue
        subjects = [k for k in fan[h] if t[k].rel.startswith("nsubj") and spans[k]]
        if len(subjects) != 1 or _feat(t[subjects[0]], "Case") != "Nom":
            continue
        x, y = spans[subjects[0]]
        if not (x == b + 1 and x < y <= h and y - x <= 6 and h - y <= 2):
            continue
        if any(
            t[k].rel in {"conj", "acl", "acl:relcl"}
            or t[k].pos not in {"PRON", "PROPN", "NOUN", "ADP", "DET", "ADJ"}
            or t[k].rel == "appos"
            and t[k].head == subjects[0]
            for k in range(x, y)
        ):
            continue
        if (
            w[x] in {"он", "она", "они", "оно", "сам", "сама", "это"}
            or not t[x].word[0].isalpha()
            or not t[y].word.islower()
            or set(w[x:h]) & _SCOPE
            or any(z.pos != "ADV" for z in t[y:h])
            or any(z.rel == "conj" for z in t if z.head == h)
        ):
            continue
        subject = " ".join(z.word for z in t[x:y])
        report = " ".join(z.word for z in t[1:b])
        yield _Rule(
            0, y + 1, subject + ", как " + report + ", " + t[y].word, "position", 1.22
        )


def _clause_opening(t, w):
    """Check a clause boundary and keep its existing scope."""
    if len(t) < 5:
        return
    if w[:3] in {("кроме", "того", ","), ("помимо", "этого", ",")}:
        if (
            t[0].head == 1
            and t[1].rel == "parataxis"
            and t[1].head >= 3
            and t[t[1].head].rel == "root"
            and t[3].pos
            in {"NOUN", "VERB", "PRON", "PROPN", "ADJ", "DET", "ADP", "AUX"}
            and t[3].word.isalpha()
            and w[3]
            not in {
                "что",
                "как",
                "чтобы",
                "кто",
                "который",
                "сколько",
                "где",
                "когда",
                "куда",
                "если",
                "же",
                "к",
                "при",
            }
            and _feat(t[3], "Case") != "Dat"
            and not any(
                n.lemma in {"что", "кто", "который", "сколько", "какой", "чей"}
                for n in t[3:6]
            )
            and "также" not in w
        ):
            yield _Rule(0, 4, "к тому же " + t[3].word, "additional", 1.1)
    # Do not reverse к тому же. It can be a dative argument of the
    # predicate, even if a pronoun follows (К тому же он вернулся).
    if (
        w[0] != "если"
        or t[0].rel != "mark"
        or t[0].head <= 0
        or w[1] in {"бы", "не", "же", "даже", "только"}
    ):
        return
    c = t[0].head
    main = t[c].head
    if (
        t[c].rel != "advcl"
        or main <= c
        or t[main].rel != "root"
        or t[c].pos != "VERB"
        or t[main].pos != "VERB"
        or "VerbForm=Fin" not in t[main].feats
        or "Mood=Ind" not in t[main].feats
        or "бы" in w
        or "ли" in w
        or w.count("если") != 1
    ):
        return
    _, spans = _topology(t)
    if not spans[c] or spans[c][0] != 0:
        return
    cut = spans[c][1]
    if w[cut - 1] == ",":
        cut -= 1
    if (
        not c < cut < main
        or w[cut] != ","
        or any(z.pos == "PUNCT" for z in t[:cut])
        or w[cut + 1]
        in {
            "а",
            "но",
            "тогда",
            "то-то",
            "ведь",
            "даже",
            "лишь",
            "значит",
            "так",
            "если",
        }
    ):
        return
    j = cut + 1
    if w[j] == "то":
        if (
            t[j].rel == "mark"
            and t[j].head == main
            and t[j].pos == "SCONJ"
            and w[j + 1] in {"он", "она", "они", "мы", "вы", "я", "ты"}
            and "то" not in w[j + 1 :]
            and _feat(t[c], "Tense") == _feat(t[main], "Tense") == "Fut"
            and "не" not in w[:cut]
        ):
            yield _Rule(j, j + 2, t[j + 1].word, "condition", 0.95)
    elif (
        t[j].pos in {"NOUN", "PRON", "ADP", "ADJ", "PROPN", "VERB", "DET"}
        and t[j].word.isalpha()
    ):
        yield _Rule(j, j + 1, "то " + t[j].word, "condition", 1.05)


def _proposition(t, mark):
    """Distinguish a subordinate assertion from an indirect question.

    The parser sometimes labels an interrogative что as a conjunction.
    Require a subject and an overt object for a transitive predicate.
    Apply the same check down a chain of dependent infinitives.
    """
    pred = t[mark].head
    if t[mark].rel != "mark" or t[mark].pos != "SCONJ" or pred <= mark:
        return False
    sub = t[pred]
    if sub.pos not in {"VERB", "ADJ"} or sub.lemma in _REPORT:
        return False
    if not any(
        u.head == pred and u.rel.startswith("nsubj") and _feat(u, "Case") == "Nom"
        for u in t[mark + 1 :]
    ):
        return False
    if not (
        "VerbForm=Fin" in sub.feats
        or "Variant=Short" in sub.feats
        or any(u.head == pred and u.pos == "AUX" for u in t[mark + 1 :])
    ):
        return False
    while True:
        children = [k for k in range(mark + 1, len(t)) if t[k].head == pred]
        complements = [k for k in children if t[k].rel == "xcomp"]
        if complements:
            if len(complements) != 1 or complements[0] <= pred:
                return False
            pred = complements[0]
            if t[pred].pos != "VERB" or "VerbForm=Inf" not in t[pred].feats:
                return False
            continue
        if t[pred].pos != "VERB" or any(t[k].rel in {"obj", "ccomp"} for k in children):
            return True
        return not any(
            p.tag.POS in {"VERB", "INFN"} and "tran" in p.tag
            for p in _morphology().parse(t[pred].word)
        )


def _complement(t, w):
    """Alternate explicit and implicit pronominal complements."""
    for i, v in enumerate(t):
        if v.pos == "NOUN":
            frame = _NOMINAL.get(v.lemma)
            if v.lemma == "вывод":
                if (
                    not i
                    or w[i - 1] != "к"
                    or v.head < 0
                    or t[v.head].lemma not in {"прийти", "приходить"}
                ):
                    continue
            elif v.rel not in {"nsubj", "nsubj:pass", "obj"}:
                continue
        elif v.pos == "VERB" and "VerbForm=Fin" in v.feats and "Mood=Ind" in v.feats:
            frame = ("о", "том") if v.lemma in _REPORT else _FRAMES.get(v.lemma)
        else:
            continue
        if not frame or any(u.head == i and u.pos == "PART" for u in t):
            continue
        if set(w[max(0, i - 3) : i]) & _SCOPE:
            continue
        full = w[i + 1 : i + 3] == frame
        j = i + 4 if full else i + 2
        if (
            w[j - 1 : j + 1] != (",", "что")
            or j + 1 >= len(t)
            or not t[j + 1].word[0].isalnum()
            or w[j + 1] in {"же", "бы", "ли", "именно"}
        ):
            continue
        if not _proposition(t, j):
            continue
        sub = t[t[j].head]
        if full:
            if (
                sub.rel == "acl"
                and sub.head == i + 2
                and t[i + 2].head == i
                and (v.pos == "VERB" or t[i + 2].rel == "nmod")
                and t[i + 1].head == i + 2
            ):
                yield _Rule(i, j + 1, v.word + ", что", "short", 0.85)
        elif (
            sub.rel == ("acl" if v.pos == "NOUN" else "ccomp")
            and sub.head == i
            and "том" not in w[j + 1 : j + 8]
        ):
            # Keep the conjunction and the opening word together so that
            # a simultaneous reorder cannot move a time or case adjunct
            # across the complement boundary.
            if v.lemma in {
                "сказать",
                "говорить",
                "рассказывать",
                "сообщать",
                "сообщаться",
            }:
                continue
            if len(t) - j > 17 or any(u.rel == "acl:relcl" for u in t[j + 1 :]):
                continue
            out = v.word + " " + " ".join(frame) + ", что " + t[j + 1].word
            yield _Rule(i, j + 2, out, "full", 1.3)


def _fixed(t, i, count):
    return i + count <= len(t) and all(
        t[k].rel == "fixed" and t[k].head == i for k in range(i + 1, i + count)
    )


_APPROX = frozenset({"примерно", "около", "порядка", "приблизительно"})
_LIMITS = frozenset({"более", "менее", "свыше"})
_UNITS = frozenset({"%", "млн", "млрд", "трлн", "тыс", "км", "см", "мм", "м", "кг"})


def _amounts(t, w):
    """Use only written units without visible case endings, never dates."""
    for i, op in enumerate(t[:-2]):
        if w[i] not in _APPROX and w[i] not in _LIMITS:
            continue
        if i and (
            t[i - 1].pos in {"ADP", "PART", "NUM"}
            or w[i - 1]
            in _SCOPE | {"чуть", "немного", "или", "почти", "ровно", "всего"}
        ):
            continue
        j = i + 1
        if w[j] == "чем" and w[i] in {"более", "менее"} and t[j].rel == "fixed":
            j += 1
        if (
            j + 1 >= len(t)
            or t[j].pos != "NUM"
            or not re.fullmatch(r"[0-9]+(?:,[0-9]+)?", w[j])
        ):
            continue
        unit = t[j + 1]
        if (
            unit.word not in _UNITS
            or t[j].head != j + 1
            or not t[j].rel.startswith("nummod")
        ):
            continue
        if op.pos not in {"ADP", "ADV"} or op.rel not in {
            "case",
            "advmod",
            "nummod:gov",
        }:
            continue
        if w[i] in _APPROX:
            # Do not introduce the looser, colloquial порядка.
            choices = ("около", "примерно", "приблизительно")
        elif w[i] == "менее":
            choices = ("менее", "менее чем")
        else:
            choices = ("более", "более чем", "свыше")
        for alt in choices:
            if "чем" in alt and "чем" in w[max(0, i - 6) : i] + w[j : j + 6]:
                continue
            if alt != " ".join(w[i:j]):
                yield _Rule(
                    i, j, alt, "amount", 1.08 if alt == "приблизительно" else 0.85
                )


def _links(t, w):
    """The comma in a split subordinate conjunction belongs to the phrase."""
    for i, n in enumerate(t):
        if (
            w[i : i + 5] == ("несмотря", "на", "то", ",", "что")
            and (not i or w[i - 1] == ",")
            and n.head == i + 2
            and t[i + 1].rel == "fixed"
            and _proposition(t, i + 4)
            and t[t[i + 4].head].rel == "acl"
            and t[t[i + 4].head].head == i + 2
            and "но" not in w
            and w[i + 5 : i + 6] not in {("бы",), ("и",), ("же",)}
        ):
            yield _Rule(i, i + 5, "хотя", "concession", 0.95)
        if (
            w[i] == "это"
            and w[i + 1 : i + 4] in {("значит", ",", "что"), ("означает", ",", "что")}
            and n.head == i + 1
            and n.rel == "nsubj"
            and t[i + 1].pos == "VERB"
            and t[i + 3].rel == "mark"
            and t[i + 3].head > i + 3
        ):
            alt = "означает" if w[i + 1] == "значит" else "значит"
            yield _Rule(i + 1, i + 2, alt, "inference", 0.85)


def _discourse(t, w):
    for i, v in enumerate(t):
        pair = w[i : i + 2]
        lead = not i or w[i - 1] == ","
        if (
            lead
            and w[i : i + 3] == ("к", "слову", ",")
            and v.head == i + 1
            and t[i + 1].rel == "parataxis"
        ):
            yield _Rule(i, i + 2, "кстати", "aside", 0.8)
        if lead and pair == ("кстати", ",") and v.rel == "parataxis":
            yield _Rule(i, i + 1, "к слову", "aside", 0.85)
        if (
            lead
            and pair in {("скорее", "всего"), ("вероятнее", "всего")}
            and w[i + 2 : i + 3] == (",",)
        ):
            if (
                v.rel in {"parataxis", "advmod"}
                and t[i + 1].head == i
                and v.head > i + 2
            ):
                alt = "скорее" if w[i] == "вероятнее" else "вероятнее"
                yield _Rule(i, i + 1, alt, "likelihood", 0.95)
        if (
            lead
            and pair in {("другими", "словами"), ("иными", "словами")}
            and w[i + 2 : i + 3] == (",",)
        ):
            if v.head == i + 1 and t[i + 1].rel == "parataxis":
                alt = "другими" if w[i] == "иными" else "иными"
                yield _Rule(i, i + 1, alt, "restatement", 0.8)
        if (
            not i
            and pair == ("то", "есть")
            and v.rel == "mark"
            and _fixed(t, i, 2)
            and len(t) > 4
        ):
            if w[2] == ",":
                yield _Rule(i, i + 2, "иными словами", "restatement", 1.1)
            elif t[2].word.isalpha() and t[2].pos not in {"PART", "CCONJ", "SCONJ"}:
                for alt in ["иными", "другими"]:
                    yield _Rule(
                        i, i + 3, alt + " словами, " + t[2].word, "restatement", 1.15
                    )
        if pair in {("по", "сравнению"), ("в", "сравнении")} and w[i + 2 : i + 3] in {
            ("с",),
            ("со",),
        }:
            if (
                v.rel == "case"
                and _fixed(t, i, 3)
                and v.head > i + 2
                and _feat(t[v.head], "Case") == "Ins"
            ):
                alt = "по сравнению" if w[i] == "в" else "в сравнении"
                yield _Rule(i, i + 2, alt, "comparison", 0.95)
        if (
            w[i] in {"имеется", "имеются"}
            and v.pos == "VERB"
            and "Tense=Pres" in v.feats
            and any(
                z.head == i and z.rel == "nsubj" and _feat(z, "Case") == "Nom"
                for z in t[i + 1 :]
            )
            and not (set(w[max(0, i - 2) : i]) & {"не", "ни", "то", "что", "а", "и"})
            and w[i + 1 : i + 2] not in {("ли",), ("в",), ("же",)}
            # A neighbouring conjunction can also be rewritten by the
            # main bank. Avoid stacking near-identical subordinators.
            and sum(z.pos == "SCONJ" for z in t[:i]) < 2
        ):
            yield _Rule(i, i + 1, "есть", "existence", 1.0)
        if (
            pair == ("как", "минимум") or w[i : i + 3] == ("по", "меньшей", "мере")
        ) and v.rel == "advmod":
            j = i + (2 if w[i] == "как" else 3)
            if not _fixed(t, i, j - i) or j >= len(t) or t[j].word == "," or v.head < j:
                continue
            if t[j].pos in {"ADP", "NUM"} and (not i or w[i - 1] not in _SCOPE):
                alt = "по меньшей мере" if w[i] == "как" else "как минимум"
                yield _Rule(i, j, alt, "minimum", 0.95)


def _variants(text, folder):
    parser = _load("ru", (Path(folder) / "parser").resolve())
    hidden = _protected_blocks(text)
    compounds = partial(_compounds, government=bool(_GOVERNMENT.search(text)))
    # The generic mask handles quotes and detached blocks. Also freeze
    # unquoted speech introduced on the same line, even across sentences.
    for block in re.finditer(r":[ \t]*(?:\r?\n[ \t]*)?[А-ЯЁA-Z][^\r\n]*", text):
        if not hidden[block.start()]:
            hidden[block.start() : block.end()] = b"\1" * len(block[0])
    for off, s in sentences(text):
        # A lower-case continuation can be a list, an explanation or an
        # unmarked excerpt. Ignore the remainder of this sentence only.
        if (colon := re.search(r":[ \t]*[а-яёa-z]", s)) and not hidden[
            off + colon.start()
        ]:
            hidden[off + colon.start() : off + len(s)] = b"\1" * (
                len(s) - colon.start()
            )
        if (
            len(s) > 1500
            or not (_TRIGGER.search(s) or _PAIR.search(s) or ", " in s)
            or s.endswith(("?", "!"))
        ):
            continue
        spans = tuple(_TOKEN.finditer(s))
        if (
            not 4 <= len(spans) <= 130
            or any(c in s for c in "<>@_[]{}\\")
            or all(hidden[off : off + len(s)])
        ):
            continue
        raw = tuple(m.group() for m in spans)
        lock = _frozen(raw)
        if lock is None:
            continue
        t = parser.parse(raw)
        if not t:
            continue
        w = tuple(n.word.lower() for n in t)
        for family in (
            _titles,
            _posts,
            compounds,
            _opinion,
            _reporting,
            _intro,
            _clause_opening,
            _complement,
            _amounts,
            _links,
            _discourse,
        ):
            for r in family(t, w):
                start, stop = off + spans[r.a].start(), off + spans[r.b - 1].end()
                old = text[start:stop]
                if (
                    any(hidden[start:stop])
                    or lock.intersection(range(r.a, r.b))
                    or re.search(r"[^\w, -]", old)
                    or start
                    and text[start - 1] in "-‐‑/\\"
                    or stop < len(text)
                    and text[stop] in "-‐‑/\\"
                    or "  " in old
                    or " , " in old
                    or not old[0].isalpha()
                    or not old[-1].isalnum()
                    or (old[0].isupper() and r.a or old.isupper())
                    and r.kind != "media"
                ):
                    continue
                new = r.output
                if old[0].isupper() and not r.a:
                    new = new[0].upper() + new[1:]
                yield Edit(start, stop, new, r.cost, "attribution-" + r.kind)


def edits(text: str, folder: Path) -> list[Edit]:
    if not re.search("[А-Яа-яЁё]", text):
        return []
    out = []
    last = {}
    for e in sorted(_variants(text, folder), key=lambda e: (e.start, e.cost, e.text)):
        key = e.kind.removeprefix("attribution-")
        gap = {
            "additional": 1350,
            "report": 1050,
            "title": 900,
            "former": 600,
            "media": 1200,
            "premier": 800,
            "compound": 290,
            "full": 1100,
            "view": 570,
            "aside": 710,
        }.get(key, 350)
        if 0 < e.start - last.get(key, -10000) < gap:
            continue
        out.append(e)
        last[key] = e.start
    return out
