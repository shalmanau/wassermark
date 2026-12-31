"""Generate context-bound grammatical alternatives in Russian prose.

Only the writer runs the local parser and morphology. A construction must
change spoken words. The reader does not reconstruct these alternatives.
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
import re

from .meaning_constructions import (
    _Rule,
    _change_case,
    _children,
    _feat,
    _frozen,
    _lower_limit,
    _quantities,
    _role,
    _years,
)
from .meaning_editor import sentences
from .meaning_mentions import _protected
from .meaning_syntax import _TOKEN, _agreement, _inflect, _load, _morphology
from .meaning_text import Edit, words

_RUS = re.compile("[а-яёА-ЯЁ]")
_MARKUP = re.compile(r"[<>/@\\_`]|^[–—-]")
_YEAR = re.compile(r"(?:1[0-9]{3}|20[0-9]{2})")
_MONTHS = frozenset(
    "январь февраль март апрель май июнь июль август сентябрь октябрь ноябрь декабрь".split()
)
_PERIODS = frozenset(
    "секунда минута час сутки день неделя месяц год десятилетие столетие век".split()
)
_SCOPE = frozenset(
    "не ни только лишь также именно даже либо же как якобы тоже между соответственно оба обе".split()
)
_BOUND = frozenset(",;:—.!?…")


def _possible_case(word, *cases):
    """A competing reading in the dictionary can override the best UD parse."""
    return any(
        p.is_known
        and p.tag.case in cases
        and p.tag.POS in {"NOUN", "ADJF", "PRTF", "NPRO"}
        for p in _morphology().parse(word)
    )


def _simple(t, w):
    """Grammatical operators with local scope, leaving content words alone."""
    for i, u in enumerate(t):
        prev = w[i - 1] if i else ""
        nxt = w[i + 1] if i + 1 < len(w) else ""
        key = w[i]
        if not nxt or nxt in _BOUND or prev in {"ни", "не"}:
            continue
        lead = not i or prev in {",", ";"}
        if (
            key in {"позже", "позднее"}
            and u.pos in {"ADV", "ADJ"}
            and u.rel in {"advmod", "obl", "orphan"}
        ):
            if key == "позже" or nxt == "чем" or not _feat(u, "Case"):
                yield _Rule(
                    i,
                    i + 1,
                    "позднее" if key == "позже" else "позже",
                    "comparison",
                    0.6,
                )
        if key in {"затем", "впоследствии"} and u.rel == "advmod" and lead:
            if (
                key == "затем"
                and nxt not in {"чтобы", "и", "же", "ли"}
                and "чтобы" not in w
                and not nxt.isdecimal()
                and (not i or t[i + 1].pos in {"VERB", "AUX", "PRON"})
            ):
                yield _Rule(i, i + 1, "после этого", "sequence", 0.95)
            if (
                key == "впоследствии"
                and u.head >= 0
                and t[u.head].pos == "VERB"
                and "VerbForm=Fin" in t[u.head].feats
                and "Aspect=Imp" in t[u.head].feats
            ):
                yield _Rule(i, i + 1, "в дальнейшем", "later", 1.05)
        if (
            w[i : i + 2] == ("после", "этого")
            and lead
            and i + 2 < len(t)
            and t[i + 1].pos == "PRON"
            and _feat(t[i + 2], "Case") != "Gen"
            and t[i + 2].pos != "NUM"
            and not _possible_case(t[i + 2].word, "gent", "gen2")
        ):
            yield _Rule(i, i + 2, "затем", "sequence", 1.0)
        if (
            key == "только"
            and u.pos == "PART"
            and prev != "как"
            and nxt not in {"что", "лишь", "бы", "и"}
        ):
            if not any(
                z in {"как", "не", "только", "ни", "бы"} for z in w[max(0, i - 3) : i]
            ):
                if t[i + 1].pos in {"ADP", "NUM"} and "но" not in w[i + 1 :]:
                    yield _Rule(i, i + 1, "лишь", "focus", 1.0)
        if (
            key == "лишь"
            and t[i + 1].pos in {"ADP", "NUM"}
            and prev not in {"всего", "только", "едва"}
        ):
            yield _Rule(i, i + 1, "только", "focus", 0.9)
        if (
            key in {"но", "однако"}
            and lead
            and nxt not in {"и", "также", "же", "ведь", "зато", "вот"}
        ):
            if u.pos in {"CCONJ", "ADV", "SCONJ"} and (
                not i or u.rel in {"cc", "parataxis"}
            ):
                if i and (
                    u.head <= i
                    or t[u.head].pos not in {"VERB", "AUX"}
                    or "VerbForm=Fin" not in t[u.head].feats
                    or i >= 2
                    and t[i - 2].pos in {"ADJ", "ADV"}
                    and t[i + 1].pos in {"ADJ", "ADV"}
                ):
                    continue
                if not i and w[i + 1 : i + 3] == ("так", "как"):
                    continue
                if not i or not {"не", "ни", "только", "лишь", "хотя"} & set(
                    w[max(0, i - 12) : i]
                ):
                    yield _Rule(
                        i,
                        i + 1,
                        "но" if key == "однако" else "однако",
                        "contrast",
                        0.85,
                    )
        if key == "поэтому" and u.rel == "advmod" and lead and nxt not in {"и", "же"}:
            yield _Rule(i, i + 1, "по этой причине", "effect", 1.05)
        if (
            key == "чтобы"
            and u.rel == "mark"
            and u.head > i
            and lead
            and "VerbForm=Inf" in t[u.head].feats
            and nxt not in {"лишь", "только"}
        ):
            if (
                t[u.head].rel == "advcl"
                and not set(w[max(0, i - 5) : i])
                & {"то", "того", "тем", "том", "не", "затем", "что", "лишь"}
                # With "сказал, чтобы..." an attachment to the verb is
                # compatible with reported speech as well as a purpose.
                and (
                    not i
                    or (0 <= t[u.head].head < i - 2 and t[t[u.head].head].pos == "VERB")
                )
            ):
                yield _Rule(i, i + 1, "для того чтобы", "goal", 1.5)
        if (
            lead
            and (not i or not {"не", "ни"} & set(w[:i]))
            and (u.pos == "SCONJ" or u.rel == "mark")
        ):
            length = (
                2
                if w[i : i + 2] in {("так", "как"), ("потому", "что")}
                else (1 if key == "поскольку" else 0)
            )
            if length and i + length < len(t) and w[i + length] not in {"бы", ",", "и"}:
                for option in ("так как", "поскольку", "потому что"):
                    if option != " ".join(w[i : i + length]) and (
                        i or option != "потому что"
                    ):
                        yield _Rule(i, i + length, option, "causal", 0.85)
        if key in {"по", "согласно"} and u.rel == "case" and u.head > i and lead:
            host = t[u.head]
            if (
                host.lemma
                in {"данные", "сведение", "информация", "сообщение", "оценка"}
                and _feat(host, "Case") == "Dat"
                and "," in w[u.head + 1 : u.head + 10]
            ):
                yield _Rule(
                    i, i + 1, "по" if key == "согласно" else "согласно", "source", 0.8
                )
        if w[i : i + 2] == ("в", "ходе"):
            k = i + 2
            while k < len(t) and t[k].pos in {"ADJ", "DET"}:
                k += 1
            if (
                k < len(t)
                and t[k].pos == "NOUN"
                and _feat(t[k], "Case") == "Gen"
                and t[k].lemma.endswith(("ние", "тие", "ция", "нка", "ство"))
            ):
                yield _Rule(i, i + 2, "во время", "event", 1.0)
        if key == "совместно" and nxt in {"с", "со"} and u.rel == "advmod":
            yield _Rule(i, i + 1, "вместе", "joint", 0.9)
        if (
            w[i : i + 2] == ("в", "основном")
            and u.rel in {"case", "advmod"}
            and i + 2 < len(t)
            and t[i + 1].rel not in {"amod", "det", "nmod"}
            and t[i + 1].pos not in {"ADJ", "DET"}
            and _feat(t[i + 2], "Case") != "Loc"
            and not _possible_case(t[i + 2].word, "loct", "loc2")
        ):
            yield _Rule(i, i + 2, "главным образом", "mainly", 1.0)
        if (
            w[i : i + 2] == ("главным", "образом")
            and u.rel in {"amod", "advmod"}
            and i + 2 < len(t)
            and _feat(t[i + 2], "Case") not in {"Gen", "Loc"}
            and not _children(t, i + 1, "nmod")
        ):
            yield _Rule(i, i + 2, "в основном", "mainly", 1.0)
        if (
            w[i : i + 3] == ("в", "настоящее", "время")
            and i + 3 < len(w)
            and _feat(t[i + 3], "Case") != "Gen"
            and (u.rel == "advmod" or t[i + 2].rel == "obl")
            and (pred := u.head if u.rel == "advmod" else t[i + 2].head) >= i + 3
            and "сейчас" not in w
            and "Tense=Pres" in t[pred].feats
        ):
            yield _Rule(i, i + 3, "сейчас", "now", 0.95)
        if (
            key == "сейчас"
            and u.rel == "advmod"
            and nxt not in {"же", "или", "либо"}
            and prev not in _SCOPE | {"и", "прямо", "уже", "у", "в", "во"}
            and all(n.lemma != "время" for n in t)
            and u.head >= 0
            and "Tense=Pres" in t[u.head].feats
        ):
            yield _Rule(i, i + 1, "в настоящее время", "now", 1.15)


def _intro(t, w):
    """Parenthetical examples and overt additive adverbs."""
    for i, u in enumerate(t):
        if i and w[i - 1] not in {",", ";", ":", "—"}:
            continue
        if w[i : i + 2] == ("например", ","):
            yield _Rule(i, i + 1, "к примеру", "example", 0.9)
        if i + 3 < len(t) and t[i + 3].lemma in {
            "что",
            "чтобы",
            "как",
            "кто",
            "который",
            "сколько",
            "где",
            "когда",
            "куда",
        }:
            continue
        if w[i : i + 3] == ("к", "примеру", ","):
            yield _Rule(i, i + 2, "например", "example", 0.8)
        if w[i : i + 3] in {
            ("кроме", "того", ","),
            ("помимо", "этого", ","),
            ("кроме", "этого", ","),
        } and not any(s.lemma in {"этот", "это", "тот"} for s in t[i + 3 : i + 5]):
            yield _Rule(
                i,
                i + 2,
                "помимо этого" if w[i + 1] == "того" else "кроме того",
                "more",
                0.85,
            )
        if (
            w[i : i + 2] == ("также", ",")
            or i
            or w[i] != "также"
            or len(w) < 3
            or w[i + 1] in {"и", "же"}
        ):
            continue
        if u.rel == "advmod" and t[i + 1].word.islower():
            yield _Rule(i, i + 1, "кроме того,", "more", 1.0)


def _calendar(t, w):
    for rule in _years(t):
        # Ellipsis in "того года", numbered objects and date ranges is
        # ambiguous. Require a complete explicit date in the source.
        if rule.kind == "year-case":
            if rule.b < len(t) and w[rule.b] in {
                "и",
                "или",
                "–",
                "—",
                "по",
                "до",
                "рождения",
            }:
                continue
            if (
                rule.a
                and t[rule.a - 1].lemma in _MONTHS
                and rule.a >= 3
                and w[rule.a - 2].isdecimal()
                and w[rule.a - 3] in {"от", "с", "по", "к", "до", "после", "начиная"}
            ):
                continue
        yield rule
    for i, u in enumerate(t):
        if (
            not i
            or u.lemma not in {"век", "столетие"}
            or not re.fullmatch(r"[IVX]{1,6}", t[i - 1].word)
        ):
            continue
        if (
            _feat(u, "Number") != "Sing"
            or i > 1
            and (w[i - 2] in {"–", "—", "-", "и"} or t[i - 2].pos in {"ADJ", "DET"})
            or any(
                z.head == i and z.rel == "amod" and k != i - 1 for k, z in enumerate(t)
            )
        ):
            continue
        case = {"Gen": "gent", "Loc": "loct", "Ins": "ablt", "Dat": "datv"}.get(
            _feat(u, "Case")
        )
        if case is None:
            continue
        other = "век" if u.lemma == "столетие" else "столетие"
        if new := _inflect(other, {"NOUN", "nomn", "sing"}, {"NOUN", "sing", case}):
            yield _Rule(i, i + 1, new, "century", 0.9)


_CARDINALS = (
    "",
    "",
    "два",
    "три",
    "четыре",
    "пять",
    "шесть",
    "семь",
    "восемь",
    "девять",
    "десять",
    "одиннадцать",
    "двенадцать",
    "тринадцать",
    "четырнадцать",
    "пятнадцать",
    "шестнадцать",
    "семнадцать",
    "восемнадцать",
    "девятнадцать",
    "двадцать",
)


def _counts(t, w):
    """Spell out small cardinal counts only with a compatible governed noun."""
    for i, u in enumerate(t):
        if not re.fullmatch(r"[1-9][0-9]?", u.word) or not 1 < int(u.word) < len(
            _CARDINALS
        ):
            continue
        if u.head != i + 1 or not u.rel.startswith("nummod"):
            continue
        host = t[u.head]
        if (
            host.pos != "NOUN"
            or not host.word.islower()
            or host.lemma in _MONTHS
            or len(host.word) < 3
            or host.word in {"тыс", "млн", "млрд", "трлн"}
            or "Abbr=Yes" in host.feats
            or _feat(host, "Case") != "Gen"
        ):
            continue
        if any(x.word.isdecimal() for x in t[max(i - 6, 0) : i]) or any(
            x.word.isdecimal() for x in t[i + 1 : i + 7]
        ):
            continue
        if i and (
            t[i - 1].word.isdecimal()
            or t[i - 1].word in {"№", "–", "—", "-", "/", ":", "+", "−", "×"}
            or t[i - 1].pos in {"ADJ", "DET", "NUM"}
        ):
            continue
        if any(n.head == u.head and n.rel in {"conj", "cc", "amod", "det"} for n in t):
            continue
        n = int(u.word)
        prep = w[i - 1] if i else ""
        if prep in {
            "из",
            "среди",
            "для",
            "до",
            "после",
            "без",
            "более",
            "менее",
            "свыше",
            "около",
            "от",
        }:
            if _feat(host, "Number") != "Plur":
                continue
            form = _inflect(_CARDINALS[n], {"NUMR", "nomn"}, {"NUMR", "gent"})
        elif (
            _role(host) in {"nsubj", "obj"}
            and not _children(t, u.head, "case")
            and (not i or t[i - 1].pos not in {"ADP", "SCONJ", "CCONJ", "PART"})
            or (host.lemma in _PERIODS and prep in {"через", "за", "на"})
            or (host.lemma == "раз" and prep == "в")
        ):
            if _feat(host, "Number") != ("Sing" if n < 5 else "Plur"):
                continue
            if n == 2 and _feat(host, "Gender") not in {"Masc", "Fem", "Neut"}:
                continue
            if _role(host) == "obj" and n < 5 and _feat(host, "Animacy") == "Anim":
                continue
            form = "две" if n == 2 and _feat(host, "Gender") == "Fem" else _CARDINALS[n]
        else:
            continue
        if form:
            if prep in {"более", "менее", "свыше", "около"}:
                # The quantifier decides the case, so another proposal must
                # not independently change it while this numeral is inflected.
                yield _Rule(i - 1, i + 1, prep + " " + form, "count", 1.25)
            else:
                yield _Rule(i, i + 1, form, "count", 1.25)


def _cycles(t, w):
    """A complete duration can be placed before or after its temporal marker."""
    for i in range(len(t) - 2):
        j = i + 1 if w[i] == "через" else i
        if (
            w[i] != "через"
            and w[i + 2] != "спустя"
            or t[j + 1].lemma not in _PERIODS
            or i
            and w[i - 1]
            in {"не", "ещё", "еще", "всего", "только", "лишь", "каждые", "уже"}
            or t[j].head != j + 1
            or w[i + 3 : i + 4] in {("после",), ("до",), ("с",), ("как",)}
            or not t[j].rel.startswith("nummod")
        ):
            continue
        if w[j].isdecimal() and len(w[j]) > 3 or _feat(t[j + 1], "Case") != "Gen":
            continue
        k = t[j + 1].head
        if (
            k < 0
            or t[k].pos != "VERB"
            or t[j + 1].rel != "obl"
            or "Aspect=Perf" not in t[k].feats
        ):
            continue
        if any(
            z.head == j + 1 and z.rel not in {"nummod", "nummod:gov", "case", "punct"}
            for z in t
        ):
            continue
        period = w[j] + " " + w[j + 1]
        yield _Rule(
            i, i + 3, period + " спустя" if i != j else "через " + period, "cycle", 0.95
        )


def _present_context(t, head):
    """Trace the predicate governing a present modifier through simple complements."""
    if head < 0:
        return False
    for _ in range(3):
        v = t[head]
        if "Tense=Pres" in v.feats:
            return True
        if "Tense=Past" in v.feats or "Tense=Fut" in v.feats:
            return False
        if v.head < 0 or v.rel not in {"xcomp", "nmod", "obl", "conj"}:
            break
        head = v.head
    return False


def _other_antecedent(t, index):
    """Reject another noun on the same nominal chain agreeing with который."""
    noun = t[index]
    number = _feat(noun, "Number")
    gender = _feat(noun, "Gender")
    while 0 <= t[index].head < index:
        container = t[t[index].head]
        if container.pos not in {"NOUN", "PROPN", "PRON"}:
            break
        if _feat(container, "Number") == number and (
            number == "Plur" or _feat(container, "Gender") == gender
        ):
            return True
        index = t[index].head
    return False


def _ambiguous_agent(t, i, noun):
    """A plural or masculine inanimate relative can be a direct object.

    In "дома, которые построили вчера", a mistaken subject attachment
    would turn the houses into builders. Require an overt direct object
    when an active verb has a transitive reading and the cases coincide.
    """
    if "Voice=Pass" in t[i].feats or _children(t, i, "obj"):
        return False
    if _feat(noun, "Gender") == "Fem" and _feat(noun, "Number") == "Sing":
        return False
    if _feat(noun, "Animacy") == "Anim" and (
        _feat(noun, "Gender") == "Masc" or _feat(noun, "Number") == "Plur"
    ):
        return False
    return any(p.is_known and "tran" in p.tag for p in _morphology().parse(t[i].word))


def _relative(t, w):
    """Move between subject relatives and agreeing postnominal participles.

    Direct adjacency avoids choosing a new antecedent in a genitive chain.
    A present participle can be interpreted relative to a past main verb.
    Therefore require a present main predicate before expanding such forms.
    """
    for i, u in enumerate(t):
        if (
            u.lemma in {"мочь", "смочь", "быть"}
            or u.rel not in {"acl", "acl:relcl"}
            or u.pos != "VERB"
            or u.head < 0
            or u.head + 2 > i
            or t[u.head].pos not in {"NOUN", "PROPN"}
            or w[u.head + 1] != ","
            or any(
                z.head == i
                and z.rel in {"conj", "cc", "mark", "advcl", "parataxis", "expl"}
                for z in t
            )
        ):
            continue
        if (
            i + 1 >= len(t)
            or t[i + 1].pos in {"PUNCT", "CCONJ"}
            or any(x.lemma == u.lemma for j, x in enumerate(t) if j != i)
        ):
            continue
        noun = t[u.head]
        if not (agreement := _agreement(noun)):
            continue
        num, case = agreement
        if "Tense=Pres" in u.feats and not _present_context(t, noun.head):
            continue
        if noun.rel == "conj" or any(
            z.head == u.head and z.rel in {"nummod:gov", "conj"} for z in t
        ):
            continue
        if _other_antecedent(t, u.head) or _ambiguous_agent(t, i, noun):
            continue
        rel = _inflect("который", {"ADJF", "nomn"}, {"ADJF", "nomn"} | num)
        if not rel:
            continue
        count = {"sing"} if "sing" in num else {"plur"}
        a = u.head + 2
        if (
            u.rel == "acl"
            and not any(z.lemma == "который" for z in t)
            and (
                a == i
                or (
                    a + 1 == i
                    and t[a].head == i
                    and t[a].pos == "ADV"
                    and t[a].rel == "advmod"
                    and w[a]
                    not in _SCOPE
                    | {"уже", "особенно", "вполне", "прежде", "всегда", "ещё", "еще"}
                    and not any(y.head == a for y in t)
                )
            )
            and "VerbForm=Part" in u.feats
            and "Variant=Short" not in u.feats
        ):
            finite = None
            if "Tense=Past" in u.feats and "Voice=Pass" in u.feats:
                if (
                    not _past(t)
                    or _adjectival(u.word)
                    or any(z.head == i and z.rel == "nsubj" for z in t)
                ):
                    continue
                aux = _inflect("был", {"VERB", "past"}, {"VERB", "past"} | num)
                short = _inflect(
                    u.word,
                    {"PRTF", "past", "pssv", "perf"} | case | num,
                    {"PRTS", "past", "pssv"} | num,
                )
                if aux and short:
                    finite = aux + " " + short
            elif "Tense=Past" in u.feats:
                finite = _inflect(
                    u.word,
                    {"PRTF", "past", "actv"} | case | num,
                    {"VERB", "past", "indc"} | num,
                )
            elif "Tense=Pres" in u.feats:
                finite = _inflect(
                    u.word,
                    {"PRTF", "pres", "actv"} | case | num,
                    {"VERB", "pres", "indc", "3per"} | count,
                )
            if finite:
                extra = "" if a == i else w[a] + " "
                yield _Rule(a, i + 1, rel + " " + extra + finite, "relative", 1.15)
        elif (
            u.rel == "acl:relcl"
            and w[a] == rel
            and t[a].head == i
            and _role(t[a]) == "nsubj"
            and not any(z.head == i and z.pos == "PART" for z in t)
        ):
            form = None
            if (
                i == a + 2
                and t[a + 1].lemma == "быть"
                and "Tense=Past" in t[a + 1].feats
            ):
                form = _inflect(
                    u.word,
                    {"PRTS", "past", "pssv", "perf"} | num,
                    {"PRTF", "past", "pssv"} | case | num,
                )
            elif i == a + 1 and "Tense=Past" in u.feats:
                form = _inflect(
                    u.word,
                    {"VERB", "past", "indc"} | num,
                    {"PRTF", "past", "actv"} | num | case,
                )
            elif i == a + 1 and "Tense=Pres" in u.feats:
                form = _inflect(
                    u.word,
                    {"VERB", "pres", "indc", "3per"} | count,
                    {"PRTF", "pres", "actv"} | num | case,
                )
            if form:
                yield _Rule(a, i + 1, form, "participle", 1.1)


def _repeat(prep, following):
    """Expand only uncomplicated Russian prepositions with predictable euphony."""
    if prep in {"со", "во", "ко", "об"}:
        prep = prep[:-1]
    if prep not in {
        "в",
        "к",
        "о",
        "с",
        "на",
        "из",
        "для",
        "под",
        "над",
        "по",
        "за",
        "после",
        "при",
        "от",
        "у",
    }:
        return None
    if not re.fullmatch(r"[а-яё-]{3,}", following):
        return None
    if prep == "о":
        return "об" if following[0] in "аиоуэ" else "о"
    if prep in {"в", "к", "с", "из", "под", "над", "от"} and re.match(
        r"[бвгджзйклмнпрстфхцчшщ]{2}", following
    ):
        if prep == "в" and following[0] not in "вфмнс":
            return prep
        if prep == "с" and following[0] in "бгджкптр" and following[1] in "лр":
            return prep
        return None
    return prep


def _nominal(u):
    agreement = _agreement(u)
    if not agreement:
        return False
    need = agreement[0] | agreement[1] | {"NOUN"}
    return any(
        p.is_known and need <= p.tag.grammemes for p in _morphology().parse(u.word)
    )


def _past(t):
    return any("Tense=Past" in v.feats and "VerbForm=Fin" in v.feats for v in t)


def _adjectival(word):
    return any(p.tag.POS == "ADJF" and p.is_known for p in _morphology().parse(word))


def _parallel(t, w):
    """Parallel coordination. Never change names, number ranges or negation."""
    for i, c in enumerate(t):
        if (
            not i
            or c.rel != "cc"
            or c.head <= i
            or w[i] not in {"и", "а", "или", "либо"}
            or i + 1 >= len(t)
        ):
            continue
        j = c.head
        right = t[j]
        k = right.head
        if k < 0 or k >= i or right.rel != "conj" or j - i > 6:
            continue
        left = t[k]
        if (
            right.pos != left.pos
            or right.pos not in {"NOUN", "PROPN", "ADJ", "VERB"}
            or _feat(right, "Case") != _feat(left, "Case")
            or any(
                z.head == j
                and z.rel
                in {
                    "conj",
                    "cc",
                    "nsubj",
                    "nsubj:pass",
                    "csubj",
                    "nummod",
                    "nummod:gov",
                }
                and ix != i
                for ix, z in enumerate(t)
            )
            or any(
                z.head == k
                and z.rel in {"nummod", "nummod:gov", "det", "flat", "fixed"}
                for z in t
            )
        ):
            continue
        if set(w[max(k - 4, 0) : i]) & _SCOPE or w[i + 1] in _SCOPE - {"также"}:
            continue
        if (
            w[i - 1] in _BOUND
            and not (w[i] == "а" and w[i - 1] == ",")
            or w[i + 1] in _BOUND
            or any(z.pos in {"SCONJ", "PART"} for z in t[k:j])
        ):
            continue
        if w[i] in {"или", "либо"} and right.pos in {"NOUN", "ADJ"} and w[i - 1] != ",":
            if (
                w.count("или") + w.count("либо") == 1
                and i <= k + 4
                and j <= i + 3
                and not (right.pos == "NOUN" and left.rel in {"appos", "nsubj", "root"})
                and not any(
                    z in {"если", "могут", "может", "когда", "между", "/"} for z in w
                )
            ):
                yield _Rule(
                    i, i + 1, "либо" if w[i] == "или" else "или", "alternative", 1.3
                )
            continue
        if w[i] not in {"и", "а"}:
            continue
        if right.pos in {"NOUN", "PROPN"}:
            left_case = _children(t, k, "case")
            right_case = _children(t, j, "case")
            series = len(_children(t, k, "conj")) > 1
            if any(z > 0 and w[z - 1] == "и" for z in left_case):
                # The first и introduces a correlative construction.
                continue
            if (
                k + 1 == i
                and j == i + 1
                and not _children(t, k, "nmod")
                and j + 1 < len(t)
                and t[j + 1].pos in {"NOUN", "PROPN", "ADJ"}
                and _feat(t[j + 1], "Case") == "Gen"
            ):
                # A genitive after two neighbours may be shared. Repeating
                # the preposition would suggest attachment to the second.
                continue
            if not series and (
                _children(t, k, "amod")
                and (
                    not _children(t, j, "amod")
                    or any(
                        _feat(t[m], "Number") != _feat(left, "Number")
                        for m in _children(t, k, "amod")
                    )
                )
                or _children(t, k, "det")
                and not _children(t, j, "det")
            ):
                continue
            if (
                w[i] == "и"
                and len(left_case) == 1
                and left_case[0] < k
                and not series
                and _nominal(left)
                and _nominal(right)
                and _feat(left, "Animacy") == _feat(right, "Animacy")
            ):
                p = w[left_case[0]]
                if (
                    not right_case
                    and j - i <= 4
                    and all(z.rel in {"amod", "det", "advmod"} for z in t[i + 1 : j])
                    and _feat(right, "Case")
                    and (prep := _repeat(p, w[i + 1]))
                ):
                    yield _Rule(i, i + 1, "и " + prep, "repeat", 1.15)
                elif (
                    right_case == [i + 1]
                    and p == w[i + 1]
                    and p in {"в", "на", "по", "из", "для", "с", "за", "от"}
                    and k + 1 == i
                    and j <= i + 3
                ):
                    yield _Rule(i, i + 2, "и", "contract", 1.1)
            if (
                w[i] == "а"
                and w[i - 1] == ","
                and w[i + 1] == "также"
                and i > 1
                and w[i - 2].isalnum()
            ):
                if (
                    _role(left) in {"obj", "iobj", "obl"}
                    and i + 2 < len(w)
                    and w[i + 2] != "и"
                ):
                    yield _Rule(i - 2, i + 2, t[i - 2].word + " и", "simple", 1.05)
                continue
            if (
                not _nominal(left)
                or not _nominal(right)
                or not series
                and (k == i - 1 and j == i + 1 or i - k + j - i < 4)
                or _role(left) not in {"obj", "iobj", "obl", "nmod"}
                or (_role(left) == "nmod" and any(w[m] == "по" for m in left_case))
                or right.pos == "PROPN"
            ):
                continue
        elif right.pos == "VERB":
            if (
                w[i] != "и"
                or "VerbForm=Fin" not in left.feats
                or "VerbForm=Fin" not in right.feats
                or any(
                    _feat(left, k0) != _feat(right, k0)
                    for k0 in ("Aspect", "Tense", "Number", "Gender")
                )
                or not _children(t, k, "obj")
                or not _children(t, j, "obj")
                or i - k < 3
                or _children(t, j, "nsubj")
                or _children(t, k, "advcl")
            ):
                continue
        else:
            continue
        if (
            w[i] == "и"
            and t[i - 1].word.isalpha()
            and w.count("также") == 0
            and w.count("и") < 4
            and "вместе" not in w[max(k - 6, 0) : k]
            and "между" not in w
        ):
            yield _Rule(i - 1, i + 1, t[i - 1].word + ", а также", "additive", 1.6)


def _intervals(t, w):
    """Explicit intervals and calendar ellipsis. Keep every numeric endpoint."""
    for i, u in enumerate(t):
        if (
            i + 4 >= len(t)
            or not _YEAR.fullmatch(w[i + 1])
            or not _YEAR.fullmatch(w[i + 3])
            or w[i + 1] >= w[i + 3]
            or i
            and w[i - 1] in {"период", "интервале", "примерно", "только"}
            or u.head not in {i + 1, i + 4}
            or (head := t[u.head].head) < 0
            or t[head].pos != "VERB"
            or "Aspect=Imp" not in t[head].feats
            or "VerbForm=Fin" not in t[head].feats
        ):
            continue
        if w[i] == "в" and w[i + 2] in {"–", "—", "-"} and w[i + 4] == "годах":
            yield _Rule(i, i + 5, f"с {w[i + 1]} по {w[i + 3]} год", "period", 0.9)
        elif w[i] == "с" and w[i + 2] == "по" and w[i + 4] == "год":
            yield _Rule(i, i + 5, f"в {w[i + 1]}–{w[i + 3]} годах", "period", 0.9)


def _date_owner(t, year):
    """Follow a calendar adjunct up to its event, not to another clause."""
    i = t[year].head
    for _ in range(3):
        if i < 0:
            return -1
        if t[i].pos == "VERB":
            return i
        if t[i].lemma not in _MONTHS | {
            "весна",
            "лето",
            "осень",
            "зима",
            "начало",
            "середина",
            "конец",
        } and not (t[i].pos == "NUM" and t[i].word.isdecimal() and len(t[i].word) <= 2):
            return -1
        i = t[i].head
    return -1


def _dated_passive(t, w):
    """Match an explicit calendar year in the same clause as a perfective passive."""
    # Conservative fixed cutoff for completed calendar years at data collection.
    for i, u in enumerate(t):
        if (
            u.rel != "root"
            or "Variant=Short" not in u.feats
            or "Voice=Pass" not in u.feats
            or "Aspect=Perf" not in u.feats
            or not u.word.islower()
        ):
            continue
        tag = next(
            (
                x.tag
                for x in _morphology().parse(u.word)
                if x.is_known
                and x.tag.POS == "PRTS"
                and x.tag.aspect == "perf"
                and x.tag.tense == "past"
            ),
            None,
        )
        if not tag:
            continue
        aux = _inflect(
            "был",
            {"VERB", "past"},
            {"VERB", "past", tag.number} | ({tag.gender} if tag.gender else set()),
        )
        if aux is None:
            continue
        children = [j for j, n in enumerate(t) if n.head == i]
        if any(
            t[j].rel in {"conj", "advcl", "ccomp", "xcomp", "parataxis"}
            for j in children
        ) or any(n.pos == "PART" or n.rel == "advmod" for n in t[max(0, i - 3) : i]):
            continue
        anchored = False
        for j, z in enumerate(t):
            if (
                z.lemma != "год"
                or j < 2
                or not _YEAR.fullmatch(w[j - 1])
                or int(w[j - 1]) >= 2026
                or abs(i - j) > 10
                or _date_owner(t, j) != i
                or any(
                    z in {"от", "после", "к", "с", "до", "по", "на"}
                    for z in w[max(0, j - 4) : j - 2]
                )
                or not (
                    w[j - 2] == "в"
                    or t[j - 2].lemma in _MONTHS
                    or t[j - 2].lemma in {"зима", "лето", "осень", "весна"}
                )
            ):
                continue
            if not any(
                n.pos in {"PUNCT", "VERB"}
                or n.rel in {"conj", "acl", "advcl", "nmod:poss"}
                for n in t[min(i, j) + 1 : max(i, j)]
            ):
                anchored = True
                break
        if not anchored:
            continue
        attached = [j for j in children if _role(t[j]) in {"aux", "cop"}]
        if attached == [i - 1] and t[i - 1].word == aux:
            yield _Rule(i - 1, i + 1, u.word, "elliptic", 1.3)
        elif (
            i
            and not attached
            and t[i - 1].pos not in {"AUX", "VERB", "CCONJ", "PUNCT"}
            and not any(n.lemma == "быть" for n in t)
        ):
            yield _Rule(i, i + 1, aux + " " + u.word, "copula", 0.8)


def _place(t, w):
    """Recover a locative preposition only from an overt and agreeing antecedent."""
    for i, u in enumerate(t):
        if (
            i < 2
            or w[i - 1] != ","
            or w[i] != "где"
            or u.rel != "advmod"
            or u.head <= i
            or t[u.head].rel != "acl:relcl"
            or t[u.head].head != i - 2
        ):
            continue
        head = t[i - 2]
        if (
            head.pos != "NOUN"
            or _feat(head, "Case") not in {"Loc", "Acc"}
            or _children(t, i - 2, "conj")
            or _children(t, i - 2, "nmod")
        ):
            continue
        marks = _children(t, i - 2, "case")
        if len(marks) != 1 or w[marks[0]] not in {"на", "в", "во"}:
            continue
        if not (agreement := _agreement(head)):
            continue
        rel = _inflect("который", {"ADJF", "nomn"}, {"ADJF", "loct"} | agreement[0])
        if rel:
            prep = "в" if w[marks[0]] == "во" else w[marks[0]]
            yield _Rule(i, i + 1, prep + " " + rel, "place", 1.1)


# Negative usage evidence from S87, generated by research/meaning_forms/evidence.py.
# A frequent adjective almost never modified by "наиболее" in paired corpus data
# should not acquire it just because the morphological form is possible.
_AVOID_FORMAL_DEGREE = frozenset(
    (
        "бедный больший большой весёлый взыскательный вкусный главный горячий громкий "
        "длинный добрый долгий жаркий желанный жестокий заветный знаменитый изощрённый "
        "искренний классный красивый крутой любимый маленький малый мелкий милый молодой "
        "мрачный нежный незначительный неожиданный обыкновенный обычный основный "
        "отвратительный печальный плохой прекрасный различный разнообразный разный свежий "
        "светлый северный скромный сладкий смешной сокровенный старый страшный суровый "
        "счастливый тонкий тёмный тёплый удачливый ужасный умный хороший чистый "
        "элементарный южный юный "
    ).split()
)


def _qualitative(word):
    return {
        p.normal_form
        for p in _morphology().parse(word)
        if p.is_known
        and p.tag.POS == "ADJF"
        and "Qual" in p.tag
        and "Supr" not in p.tag
    }


def _qualifiers(t, w):
    """Grammatical degree, event number and phase in explicit adverbial slots."""
    for i, u in enumerate(t):
        if u.head < 0:
            continue
        head = t[u.head]
        if u.rel == "advmod" and head.pos == "VERB":
            if (
                w[i] == "впервые"
                and not set(w[max(i - 2, 0) : i]) & {"не", "именно"}
                and not any(v.lemma == "первый" for v in t)
                and w[i + 1 : i + 3] != ("в", "истории")
                and w[i + 1 : i + 2] != ("за",)
                and "Voice=Pass" not in head.feats
                and "VerbForm=Fin" in head.feats
            ):
                yield _Rule(i, i + 1, "в первый раз", "first", 1.2)
            if (
                w[i] in {"вновь", "снова"}
                and not (set(w[max(0, i - 3) : i]) & {"и", "ещё", "еще", "опять"})
                and (not i or t[i - 1].pos != "ADP" and w[i - 1] not in {"во", "в"})
                and "VerbForm=Part" not in head.feats
            ):
                yield _Rule(
                    i, i + 1, "снова" if w[i] == "вновь" else "вновь", "again", 0.8
                )
        if u.lemma == "самый":
            if (
                i + 1 < len(t)
                and t[i + 1].pos == "ADJ"
                and not t[i + 1].word[0].isupper()
                and (quality := _qualitative(t[i + 1].word))
                and quality.isdisjoint(_AVOID_FORMAL_DEGREE)
                and _feat(t[i + 1], "Degree") != "Sup"
                and (not i or t[i - 1].lemma not in {"тот", "этот", "не", "ни"})
            ):
                yield _Rule(i, i + 1, "наиболее", "superlative", 1.2)
        if (
            w[i] == "наиболее"
            and i + 1 < len(t)
            and t[i + 1].pos == "ADJ"
            and _qualitative(t[i + 1].word)
        ):
            link = _agreement(t[i + 1])
            if not link:
                continue
            if form := _inflect(
                "самый", {"ADJF", "nomn"}, {"ADJF"} | link[0] | link[1]
            ):
                yield _Rule(i, i + 1, form, "superlative", 0.95)


# Attested S87 light-verb frames preserving aspect and complement government.
# Pattern = (light lemma, object, compact lemma, required right environment).
_LIGHT = (
    ("принимать", "участие", "участвовать", "в"),
    ("принять", "решение", "решить", "inf"),
    ("оказывать", "влияние", "влиять", "на"),
    ("оказать", "влияние", "повлиять", "на"),
    ("вести", "борьбу", "бороться", "с"),
    ("давать", "возможность", "позволять", "dative"),
    ("дать", "возможность", "позволить", "dative"),
)


def _conjugate(word, lemma, target):
    forms = set()
    for p in _morphology().parse(word):
        if (
            not p.is_known
            or p.normal_form != lemma
            or p.tag.POS not in {"INFN", "VERB", "GRND", "PRTF"}
            or p.tag.POS == "PRTF"
            and p.tag.voice != "actv"
        ):
            continue
        for other in _morphology().parse(target):
            if (
                not other.is_known
                or other.normal_form != target
                or other.tag.POS != "INFN"
                or other.tag.aspect != p.tag.aspect
            ):
                continue
            req = {p.tag.POS}
            for feature in (
                "case",
                "tense",
                "mood",
                "gender",
                "number",
                "person",
                "animacy",
                "voice",
            ):
                if value := getattr(p.tag, feature):
                    req.add(value)
            if (
                (q := other.inflect(req))
                and req <= q.tag.grammemes
                and q.normal_form == target
            ):
                forms.add(q.word if "ё" in word else q.word.replace("ё", "е"))
    return forms.pop() if len(forms) == 1 else None


def _analytic(t, w):
    for i, u in enumerate(t):
        if (
            u.pos != "VERB"
            or i + 1 >= len(t)
            or i
            and w[i - 1] in {"не", "ни"}
            or any(n.head == i and n.rel in {"advcl", "ccomp", "parataxis"} for n in t)
        ):
            continue
        for light, obj, compact, env in _LIGHT:
            if (
                u.lemma == light
                and i + 2 < len(t)
                and w[i + 1] == obj
                and t[i + 1].head == i
            ):
                if any(
                    n.head == i + 1 and n.rel not in {"nmod", "punct", "xcomp", "acl"}
                    for n in t
                ):
                    continue
                j = i + 2
                value = _conjugate(u.word, light, compact)
            elif u.lemma == compact:
                j = i + 1
                verb = _conjugate(u.word, compact, light)
                value = verb + " " + obj if verb else None
            else:
                continue
            if not value:
                continue
            if env == "inf":
                if "VerbForm=Inf" not in t[j].feats:
                    continue
            elif env == "dative":
                if (
                    _feat(t[j], "Case") != "Dat"
                    or j + 1 >= len(t)
                    or "VerbForm=Inf" not in t[j + 1].feats
                    or not any(
                        n.head == i
                        and _role(n) == "nsubj"
                        and n.pos == "NOUN"
                        and n.lemma not in _DOCUMENTS
                        and _feat(n, "Animacy") == "Inan"
                        for n in t
                    )
                ):
                    continue
            elif w[j] != env or t[j].pos != "ADP":
                continue
            if env == "dative" and j == i + 1 and t[j].pos in {"NOUN", "PRON"}:
                value = verb + " " + t[j].word + " " + obj
                j += 1
            yield _Rule(i, j, value, "analytical", 1.05)


def _aspectual(t, w):
    for i, u in enumerate(t):
        if (
            u.pos != "VERB"
            or "VerbForm=Fin" not in u.feats
            or u.lemma not in {"начать", "стать"}
        ):
            continue
        if (
            i + 1 >= len(t)
            or t[i + 1].head != i
            or "VerbForm=Inf" not in t[i + 1].feats
        ):
            continue
        if (
            t[i + 1].rel != "xcomp"
            or "Aspect=Imp" not in t[i + 1].feats
            or "Aspect=Perf" not in u.feats
            or "Tense=Past" not in u.feats
            or any(z.head == i and z.pos == "PART" for z in t)
            or any(
                z in {"не", "ни", "было", "вдруг", "заново", "только", "бы"}
                for z in w[max(0, i - 4) : i]
            )
        ):
            continue
        # A change in willingness is not an onset. Require an overt event,
        # with an imperfective transitive infinitive and a direct object.
        if not _children(t, i + 1, "obj") or not any(
            p.tag.POS == "INFN" and p.tag.transitivity == "tran" and p.is_known
            for p in _morphology().parse(t[i + 1].word)
        ):
            continue
        alt = _conjugate(u.word, u.lemma, "стать" if u.lemma == "начать" else "начать")
        if alt:
            yield _Rule(i, i + 1, alt, "onset", 1.55)


def _functional(t, w):
    """Alternations in discourse, time and relative comparison constructions."""
    for i, u in enumerate(t):
        word = w[i]
        prev = w[i - 1] if i else ""
        nxt = w[i + 1] if i + 1 < len(w) else ""
        if (
            word in {"через", "спустя"}
            and i + 2 < len(t)
            and t[i + 2].lemma in _PERIODS
        ):
            if (
                t[i + 1].pos == "NUM"
                and t[i + 1].head == i + 2
                and t[i + 2].head >= 0
                and t[t[i + 2].head].pos == "VERB"
                and "Aspect=Perf" in t[t[i + 2].head].feats
                and not set(w[max(0, i - 2) : i])
                & {"не", "ещё", "еще", "уже", "каждые"}
            ):
                yield _Rule(
                    i, i + 1, "спустя" if word == "через" else "через", "temporal", 0.9
                )
        if (
            word in {"дважды", "трижды"}
            and u.rel == "advmod"
            and u.head >= 0
            and t[u.head].pos == "VERB"
            and i + 1 < len(t)
            and t[i + 1].pos != "NUM"
            and prev not in {"не", "по", "ещё", "еще"}
        ):
            yield _Rule(
                i,
                i + 1,
                "два раза" if word == "дважды" else "три раза",
                "frequency",
                0.8,
            )
        if (
            w[i : i + 2] in {("два", "раза"), ("три", "раза")}
            and i
            and t[i - 1].pos == "VERB"
        ):
            if t[i + 1].head == i - 1 and t[i + 1].rel == "obl":
                yield _Rule(
                    i, i + 2, "дважды" if word == "два" else "трижды", "frequency", 0.75
                )
        if (
            w[i : i + 3] in {("в", "два", "раза"), ("в", "три", "раза")}
            and t[i + 2].rel == "obl"
        ):
            yield _Rule(i, i + 3, "вдвое" if nxt == "два" else "втрое", "factor", 0.8)
        if (
            word in {"вдвое", "втрое"}
            and u.rel == "advmod"
            and u.head == i + 1
            and "Degree=Cmp" in t[u.head].feats
        ):
            yield _Rule(
                i,
                i + 1,
                "в два раза" if word == "вдвое" else "в три раза",
                "factor",
                0.8,
            )
        if (
            w[i : i + 3] == ("в", "том", "числе")
            and i
            and prev == ","
            and i + 3 < len(w)
            and w[i + 3] != "и"
        ):
            if t[i + 3].pos in {"NOUN", "ADJ", "ADP"} and "и" not in w[i + 3 : i + 8]:
                yield _Rule(i, i + 3, "в том числе и", "including", 1.25)
        if (
            word == "также"
            and u.rel == "advmod"
            and not i
            and nxt != ""
            and t[i + 1].word.islower()
        ):
            yield _Rule(i, i + 1, "помимо этого,", "more", 1.1)
        if (
            word == "вскоре"
            and u.rel == "advmod"
            and u.head >= 0
            and t[u.head].pos == "VERB"
        ):
            if nxt not in {"после", "как", "же", "вслед", "за", ","} and prev not in {
                "уже",
                "вот",
                "ещё",
            }:
                yield _Rule(i, i + 1, "в скором времени", "soon", 1.45)
        if w[i : i + 3] == ("в", "скором", "времени") and t[i + 2].rel == "obl":
            yield _Rule(i, i + 3, "вскоре", "soon", 0.8)
        if (
            word in {"вначале", "сначала"}
            and u.rel == "advmod"
            and nxt not in {"же", "и"}
        ):
            if any(z in {"затем", "потом", "позже"} for z in w[i + 1 :]):
                yield _Rule(
                    i,
                    i + 1,
                    "вначале" if word == "сначала" else "сначала",
                    "before",
                    1.1,
                )
        if (
            word == "затем"
            and u.rel == "advmod"
            and not i
            and nxt.isalpha()
            and nxt not in {"чтобы", "и", "же", "ли"}
            and "чтобы" not in w
        ):
            yield _Rule(i, i + 1, "вслед за этим", "sequence", 1.25)
        if (
            w[i : i + 3] == ("в", "то", "время")
            and i + 3 < len(w)
            and w[i + 3] not in {"как", ",", "когда"}
            and i == 0
            and t[i + 2].rel == "obl"
            and t[i + 2].head >= 0
            and "Tense=Past" in t[t[i + 2].head].feats
        ):
            yield _Rule(i, i + 3, "тогда", "deictic", 1.1)
        if (
            w[i : i + 3] == ("в", "том", "же")
            and i + 3 < len(w)
            and t[i + 3].lemma in _PERIODS
            and t[i + 3].rel == "obl"
            and i + 4 < len(w)
            and w[i + 4] != "что"
            and any(_YEAR.fullmatch(x) for x in w[:i])
        ):
            yield _Rule(i, i + 3, "в этом же", "indexical", 1.2)
        if (
            w[i : i + 3] == ("в", "этом", "же")
            and i + 3 < len(w)
            and t[i + 3].lemma in _PERIODS
            and t[i + 3].rel == "obl"
            and t[i + 3].head >= 0
            and any(_YEAR.fullmatch(x) for x in w[:i])
            and "Tense=Past" in t[t[i + 3].head].feats
        ):
            yield _Rule(i, i + 3, "в том же", "indexical", 1.2)
        if (
            w[i : i + 3] == ("в", "следующем", "году")
            and t[i + 2].head >= 0
            and "Tense=Past" in t[t[i + 2].head].feats
            and t[i + 2].rel == "obl"
        ):
            yield _Rule(i, i + 3, "на следующий год", "next", 1.0)
        if (
            w[i : i + 3] == ("в", "тот", "же")
            and i + 3 < len(w)
            and w[i + 3] == "год"
            and t[i + 3].rel == "obl"
        ):
            yield _Rule(i, i + 4, "в том же году", "same", 0.95)
        if (
            word == "нежели"
            and prev == ","
            and u.rel in {"mark", "cc"}
            and nxt != "бы"
            and any("Degree=Cmp" in z.feats for z in t[max(0, i - 8) : i])
        ):
            yield _Rule(i, i + 1, "чем", "compare", 0.8)
        if (
            word == "а"
            and prev == ","
            and nxt in {"затем", "потом"}
            and i + 2 < len(w)
            and u.rel == "cc"
            and t[i + 2].pos == "VERB"
        ):
            yield _Rule(i, i + 2, "а после этого", "sequence", 1.05)


def _membership(t, w):
    """Both the wider set and the asserted membership stay explicit."""
    for i, v in enumerate(t):
        if not i or i + 3 >= len(t) or v.lemma not in {"являться", "стать", "быть"}:
            continue
        if (
            "VerbForm=Fin" not in v.feats
            or "Number=Sing" not in v.feats
            or "Mood=Ind" not in v.feats
            or w[i + 1] not in {"одним", "одной"}
            or w[i + 2] != "из"
            or any(x in w[max(i - 3, 0) : i] for x in _SCOPE)
            or w[i + 3] in {"тех", "них"}
            or t[i + 3].pos == "NUM"
        ):
            continue
        head = t[i + 2].head
        if (
            head < i + 3
            or t[head].pos != "NOUN"
            or _feat(t[head], "Number") != "Plur"
            or _feat(t[head], "Case") != "Gen"
            or t[head].head != i + 1
            or any(x.head == i + 1 and _role(x) in {"acl", "conj"} for x in t)
        ):
            continue
        governor = i + 1 if v.pos == "AUX" else i
        if (
            len(_children(t, governor, "nsubj")) != 1
            or _children(t, governor, "nsubj")[0] >= i
            or _children(t, governor, "conj")
        ):
            continue
        if v.lemma == "стать" and "Tense=Past" in v.feats:
            verb = _conjugate(v.word, v.lemma, "войти")
        elif v.lemma == "являться" or "Tense=Past" in v.feats:
            verb = _conjugate(v.word, v.lemma, "входить")
        else:
            continue
        if verb:
            yield _Rule(i, i + 3, verb + " в число", "membership", 1.05)


def _duration(t, w):
    """Use a durative reading only with an imperfective governing predicate."""
    for i, u in enumerate(t):
        if w[i : i + 2] not in {("в", "течение"), ("на", "протяжении")}:
            continue
        k = u.head
        if k == i + 1:
            k = next(
                (
                    p
                    for p in range(i + 2, min(len(t), i + 6))
                    if t[p].head == i + 1 and t[p].rel == "nmod"
                ),
                -1,
            )
        if not (i + 2 <= k < i + 6 and t[k].lemma in _PERIODS | {"сезон", "жизнь"}):
            continue
        if _feat(t[k], "Case") != "Gen" or any(x.pos == "PUNCT" for x in t[i:k]):
            continue
        governor = t[u.head].head
        if (
            governor < 0
            or t[governor].pos != "VERB"
            or "Aspect=Imp" not in t[governor].feats
            or "VerbForm=Fin" not in t[governor].feats
            or _role(t[u.head]) != "obl"
            or any(x.head == governor and x.pos == "PART" for x in t)
            or any(
                x.head == governor
                and x.rel in {"xcomp", "ccomp", "nsubj:pass", "csubj:pass"}
                for x in t
            )
            or any(y in w[i + 2 : k] for y in {"каждого", "всего", "лишь"})
            or w[k + 1 : k + 2] in {("в",), ("за",), ("подряд",)}
            or any(
                t[y].word.lower() in {"до", "к"}
                and t[y].head >= 0
                and t[t[y].head].head == governor
                for y in range(governor + 1, len(t))
            )
        ):
            continue
        yield _Rule(
            i, i + 2, "на протяжении" if w[i] == "в" else "в течение", "duration", 0.95
        )


_DOCUMENTS = frozenset(
    "постановление указ приказ решение распоряжение директива закон инструкция соглашение регламент договор правило норма".split()
)


def _government(t, w):
    """Alternate documented case frames. Preserve all object modifiers."""
    for i, x in enumerate(t):
        if not (
            not i or w[i - 1] in {",", ";"} or t[i - 1].pos in {"NOUN", "VERB", "AUX"}
        ):
            continue
        if w[i] == "согласно" and x.pos == "ADP":
            j, original, target, lead = i + 1, "Dat", "ablt", "в соответствии с"
        elif w[i : i + 3] == ("в", "соответствии", "с"):
            j, original, target, lead = i + 3, "Ins", "datv", "согласно"
        else:
            continue
        if j >= len(t):
            continue
        noun = t[j]
        if (
            noun.pos not in {"NOUN", "PROPN"}
            or _feat(noun, "Case") != original
            or noun.lemma not in _DOCUMENTS
            or t[j - 1].head != j
            or _children(t, j, "conj")
            or _children(t, j, "acl")
            or j + 1 < len(t)
            and t[j + 1].word in {"и", "или", "либо"}
        ):
            continue
        if y := _change_case(noun, target):
            yield _Rule(i, j + 1, lead + " " + y, "government", 1.05)


def _adjuncts(t, w):
    for i, x in enumerate(t):
        if i + 1 == len(t) or i and w[i - 1] in _SCOPE:
            continue
        if (
            w[i : i + 2] in {("с", "помощью"), ("при", "помощи")}
            or w[i] == "посредством"
        ):
            j = i + 1 if w[i] == "посредством" else i + 2
            k = j
            while k < min(j + 3, len(t)) and t[k].pos == "ADJ":
                k += 1
            if (
                k >= len(t)
                or t[k].pos != "NOUN"
                or _feat(t[k], "Case") != "Gen"
                or _feat(t[k], "Animacy") != "Inan"
                or x.pos != "ADP"
                or w[j] in {"и", "или"}
                or any(y.head == i + 1 and y.rel == "conj" for y in t)
            ):
                continue
            yield _Rule(
                i, j, "при помощи" if w[i] == "с" else "с помощью", "means", 1.05
            )
        if w[i : i + 2] == ("по", "окончании") and i + 2 < len(t) and x.pos == "ADP":
            if t[i + 2].pos == "NOUN" and _feat(t[i + 2], "Case") == "Gen":
                yield _Rule(i, i + 2, "после окончания", "completion", 0.9)
        if (
            w[i] == "вместе"
            and w[i + 1] in {"с", "со"}
            and i + 2 < len(w)
            and w[i + 2] not in {"тем", "этим", "ней", "им", "ним", "ними"}
            and x.head >= 0
            and t[x.head].pos == "VERB"
            and x.rel == "advmod"
            and t[i + 1].head >= i + 2
            and "Animacy=Anim" in t[t[i + 1].head].feats
            and t[t[i + 1].head].head == x.head
            and _feat(t[t[i + 1].head], "Case") == "Ins"
            and _children(t, x.head, "obj")
        ):
            yield _Rule(i, i + 1, "совместно", "joint", 1.25)
        if (
            w[i : i + 2] in {("с", "целью"), ("в", "целях")}
            and i + 2 < len(t)
            and t[i + 2].pos == "NOUN"
            and t[i + 2].lemma.endswith(("ние", "тие", "ация"))
            and _feat(t[i + 2], "Case") == "Gen"
        ):
            yield _Rule(i, i + 2, "для", "purpose", 0.95)
        if (
            w[i] == "для"
            and x.rel == "case"
            and x.head == i + 1
            and t[i + 1].rel == "obl"
            and _feat(t[i + 1], "Case") == "Gen"
            and t[i + 1].pos == "NOUN"
            and t[i + 1].lemma.endswith(("ние", "тие", "ация"))
            and _children(t, i + 1, "nmod")
            and t[i + 1].head >= 0
            and t[t[i + 1].head].pos == "VERB"
            and "Aspect=Perf" in t[t[i + 1].head].feats
            and "Voice=Pass" in t[t[i + 1].head].feats
            and not _children(t, i + 1, "conj")
            and not _children(t, t[i + 1].head, "advcl")
            and "VerbForm=Conv" not in t[t[i + 1].head].feats
            and (not i or t[i - 1].head == t[i + 1].head or i - 1 == t[i + 1].head)
            and (not i or _feat(t[i - 1], "Case") not in {"Dat", "Gen"})
        ):
            yield _Rule(i, i + 1, "с целью", "purpose", 1.35)
        if (
            w[i : i + 2] == ("во", "время")
            and i + 2 < len(w)
            and x.pos == "ADP"
            and t[i + 2].pos == "NOUN"
            and _feat(t[i + 2], "Case") == "Gen"
            and t[i + 2].lemma.endswith(("ние", "тие", "ация"))
            and t[i + 2].word.islower()
            and _children(t, i + 2, "nmod")
        ):
            yield _Rule(i, i + 2, "в ходе", "event", 1.15)


def _approx(t, w):
    """Retain plural genitive and reject age, dates, units and locations."""
    for i, x in enumerate(t[:-2]):
        if (
            w[i] not in {"около", "примерно", "приблизительно"}
            or not w[i + 1].isdecimal()
            or len(w[i + 1]) > 6
            or i
            and (w[i - 1] in _SCOPE or t[i - 1].pos == "ADP")
        ):
            continue
        n = int(w[i + 1])
        if n < 5 or n % 10 in (1, 2, 3, 4) and n % 100 not in (11, 12, 13, 14):
            continue
        k = t[i + 1].head
        if (
            k < i + 2
            or k > i + 4
            or not t[i + 1].rel.startswith("nummod")
            or t[k].lemma in _PERIODS
            or t[k].pos != "NOUN"
            or len(w[k]) < 4
            or _feat(t[k], "Number") != "Plur"
            or _feat(t[k], "Case") != "Gen"
            or _role(t[k]) not in {"obj", "nsubj"}
            or any(z.pos != "ADJ" or _feat(z, "Case") != "Gen" for z in t[i + 2 : k])
        ):
            continue
        for word in ("около", "примерно", "приблизительно"):
            if word != w[i]:
                yield _Rule(
                    i,
                    i + 2,
                    word + " " + w[i + 1],
                    "approx",
                    0.9 if word != "приблизительно" else 1.2,
                )


def _more(t, w):
    """Move a predicate-level additive particle into a parenthetical phrase."""
    for i in range(1, min(5, len(t) - 1)):
        z = t[i]
        if (
            w[i] != "также"
            or z.rel != "advmod"
            or z.head <= i
            or t[z.head].rel != "root"
            or t[z.head].pos != "VERB"
            or w.count("также") != 1
            or any(
                n.pos in {"PART", "PUNCT", "CCONJ", "SCONJ"}
                for n in t[: i + 1]
                if n is not z
            )
            or w[i + 1] in {"и", "как", "только", "вместо", "не"}
            or any(y in w for y in {"кроме", "помимо", "тоже", "ещё", "еще"})
        ):
            continue
        if not (
            len(_children(t, z.head, "nsubj")) == 1
            and _children(t, z.head, "nsubj")[0] < i
        ):
            continue
        first = t[0].word
        if any(n.pos == "NUM" for n in t) or i > 2:
            continue
        if t[0].pos == "PRON" and w[0] in {"он", "она", "они", "оно"}:
            first = w[0]
        elif t[0].pos == "NOUN" and _feat(t[0], "Animacy") == "Inan" and _nominal(t[0]):
            if any(
                p.tag.grammemes & {"Name", "Surn", "Geox", "Orgn"}
                for p in _morphology().parse(first)
            ):
                continue
            first = w[0]
        elif t[0].pos != "PROPN" or not first[:1].isupper() or i > 1:
            continue
        core = " ".join((first, *(y.word for y in t[1:i])))
        yield _Rule(0, i + 1, "кроме того, " + core, "more", 1.2)


def _holder(t, w):
    """Preserve the overt holder of an opportunity and its time of onset."""
    for i, prep in enumerate(t[:-4]):
        if (
            w[i] != "у"
            or prep.head != i + 1
            or prep.rel != "case"
            or w[i + 2] not in {"есть", "будет", "была", "появилась"}
            or w[i + 3] != "возможность"
            or "VerbForm=Inf" not in t[i + 4].feats
            or t[i + 4].head != i + 3
            or t[i + 3].head != i + 2
            or t[i + 2].rel != "root"
        ):
            continue
        actor = t[i + 1]
        if (
            actor.pos != "NOUN"
            or actor.head != i + 2
            or _feat(actor, "Case") != "Gen"
            or _feat(actor, "Animacy") != "Anim"
            or not actor.word.islower()
            or _children(t, i + 2, "conj")
            or _children(t, i + 3, "conj")
            or any(n.pos == "PART" or n.rel in {"conj", "cc", "mark"} for n in t[:i])
        ):
            continue
        if not (holder := _change_case(actor, "nomn")):
            continue
        if not (link := _agreement(actor)):
            continue
        flags = link[0]
        plural = "plur" in flags
        if w[i + 2] == "есть":
            phrase = "могут" if plural else "может"
        elif w[i + 2] == "будет":
            phrase = "смогут" if plural else "сможет"
        else:
            base = "получил" if w[i + 2] == "появилась" else "имел"
            verb = _inflect(base, {"VERB", "past"}, {"VERB", "past"} | flags)
            if not verb:
                continue
            phrase = verb + " возможность"
        yield _Rule(i, i + 4, holder + " " + phrase, "holder", 1.15)


def _necessity(t, w):
    """Necessity of an overt infinitive. Never infer ability from possibility."""
    for i, p in enumerate(t[:-1]):
        if (
            w[i] not in {"нужно", "необходимо"}
            or "VerbForm=Inf" not in t[i + 1].feats
            or p.pos not in {"ADV", "ADJ", "VERB"}
            or t[i + 1].head != i
            or any(q in w for q in {"не", "бы", "ли", "если", "что", "лишь", "только"})
            or _children(t, i, "nsubj")
            or _children(t, i, "aux")
        ):
            continue
        offer = "нужно" if w[i] == "необходимо" else "необходимо"
        yield _Rule(i, i + 1, offer, "necessity", 1.05)


def _degree_bound(t, w):
    """Keep strict inequalities strict and inclusive inequalities inclusive."""
    for i, op in enumerate(t[:-2]):
        if (
            w[i] not in {"более", "менее", "больше", "меньше"}
            or t[i + 1].pos != "NUM"
            or op.pos not in {"ADV", "ADJ", "NUM"}
            or i
            and w[i - 1] in {"или", "чуть", "немного"}
            or _feat(t[i + 1], "Case") not in {"Gen", ""}
            or t[i + 1].head != i + 2
            or _feat(t[i + 2], "Case") != "Gen"
            or t[i + 2].pos != "NOUN"
        ):
            continue
        alt = {
            "более": "больше",
            "менее": "меньше",
            "больше": "более",
            "меньше": "менее",
        }[w[i]]
        yield _Rule(i, i + 1, alt, "degree-bound", 1.05)


def _nominal_spine(t, start, head, target):
    """Inflect the agreement-bearing words only. Keep dependent groups verbatim."""
    n = t[head]
    if (
        head < start
        or head - start > 3
        or n.pos != "NOUN"
        or "Animacy=Inan" not in n.feats
        or not n.word.islower()
        or _children(t, head, "conj")
        or _children(t, head, "acl")
        or any(
            t[i].head != head
            or t[i].rel != "amod"
            or t[i].pos != "ADJ"
            or _feat(t[i], "Case") != _feat(n, "Case")
            for i in range(start, head)
        )
        or any(
            z.head == head
            and z.rel in {"amod", "appos", "det", "nummod"}
            and not start <= i < head
            for i, z in enumerate(t)
        )
    ):
        return None
    changed = []
    for z in t[start : head + 1]:
        # Inanimate masculine direct objects ending in a consonant have the
        # same accusative and nominative. No new surface form is guessed.
        if (
            target == "nomn"
            and z is n
            and "Case=Acc" in z.feats
            and "Gender=Masc" in z.feats
            and "Number=Sing" in z.feats
            and re.fullmatch(r"[а-яё-]+[бвгджзйклмнпрстфхцчшщ]", z.word)
        ):
            changed.append(z.word)
        elif form := _change_case(z, target):
            changed.append(form)
        else:
            return None
    return " ".join(changed)


def _definition(t, w):
    """Only explicit present-tense definitions with an inanimate predicate."""
    for i, verb in enumerate(t[:-1]):
        if (
            verb.rel != "root"
            or verb.lemma not in {"являться", "представлять"}
            or "Tense=Pres" not in verb.feats
            or "VerbForm=Fin" not in verb.feats
            or "Person=3" not in verb.feats
            or len(_children(t, i, "nsubj")) != 1
            or any(n.head == i and n.pos == "PART" for n in t)
        ):
            continue
        subject = _children(t, i, "nsubj")[0]
        if subject >= i or t[subject].pos not in {"NOUN", "PROPN"}:
            continue
        physical = verb.lemma == "представлять"
        if physical and (w[i + 1] != "собой" or t[i + 1].head != i):
            continue
        start = i + 2 if physical else i + 1
        role = "obj" if physical else "obl"
        cases = "Acc" if physical else "Ins"
        candidates = [
            k
            for k in _children(t, i, role)
            if k >= start and _feat(t[k], "Case") == cases
        ]
        if len(candidates) != 1:
            continue
        head = candidates[0]
        if _children(t, head, "case") or _feat(t[subject], "Number") != _feat(
            t[head], "Number"
        ):
            continue
        if physical and (obj := _nominal_spine(t, start, head, "ablt")):
            if link := _conjugate(verb.word, verb.lemma, "являться"):
                yield _Rule(i, head + 1, link + " " + obj, "predication", 1.1)
        if (
            not i
            or t[subject].pos == "PROPN"
            and any(n.head == subject and n.rel == "appos" for n in t)
            or any(z.pos not in {"NOUN", "PROPN", "ADJ", "DET"} for z in t[:i])
            or any(z.head == i and z.rel == "conj" for z in t)
            or not t[i - 1].word.isalpha()
            or not all(z.word.islower() for z in t[start : head + 1])
        ):
            continue
        if value := _nominal_spine(t, start, head, "nomn"):
            yield _Rule(
                i - 1, head + 1, t[i - 1].word + " — " + value, "definition", 1.1
            )
            if not any(n.lemma in {"этот", "это"} for n in t[:i]):
                yield _Rule(
                    i - 1,
                    head + 1,
                    t[i - 1].word + " — это " + value,
                    "definition",
                    1.25,
                )


def _concession(t, w):
    """Only a genuinely concessive subordinate clause, never 'хотя бы'."""
    for i, x in enumerate(t):
        if (
            w[i] == "хотя"
            and (not i or w[i - 1] == ",")
            and x.rel == "mark"
            and x.head > i
            and t[x.head].rel == "advcl"
            and "VerbForm=Fin" in t[x.head].feats
            and w[i + 1] not in {"бы", "и", "же", "только"}
            and "бы" not in w
            and "но" not in w
            and w.count("что") == 0
        ):
            yield _Rule(i, i + 1, "несмотря на то что", "concession", 1.55)
        if w[i : i + 4] == ("несмотря", "на", "то", "что") and (
            not i or w[i - 1] == ","
        ):
            yield _Rule(i, i + 4, "хотя", "concession", 0.95)
        if w[i : i + 2] == ("прежде", "чем") or w[i : i + 3] == ("перед", "тем", "как"):
            j = i + 2 if w[i] == "прежде" else i + 3
            if (
                j >= len(t)
                or "VerbForm=Inf" not in t[j].feats
                or t[j].rel != "advcl"
                or i
                and w[i - 1] != ","
            ):
                continue
            phrase = "перед тем как" if w[i] == "прежде" else "прежде чем"
            yield _Rule(i, j, phrase, "before", 1.15)


def _salient_time(t, w):
    """A chronological sequence must already be present in the source."""
    for i, n in enumerate(t):
        if (
            i + 1 >= len(t)
            or w[i + 1] in _BOUND
            or w[i + 1] in {"лишь", "только", "чтобы"}
        ):
            continue
        if w[i] in {"затем", "потом"} and i >= 2 and n.rel in {"advmod", "orphan"}:
            if (
                w[i - 1] == ","
                and w[i - 2].isalnum()
                and "а" not in w[:i]
                and w.count("затем") + w.count("потом") == 1
                and t[i + 1].pos in {"ADP", "VERB", "AUX", "PRON", "ADV"}
                and any(
                    z.pos == "VERB" and "VerbForm=Fin" in z.feats for z in t[: i - 1]
                )
            ):
                yield _Rule(i, i + 1, "а " + w[i], "sequence", 0.95)
            if (
                w[i - 2 : i] == (",", "а")
                and w[i + 1] not in {"уже", "же", "даже"}
                and t[i - 1].rel == "cc"
                and t[i + 1].pos in {"VERB", "ADP"}
            ):
                yield _Rule(i - 1, i + 1, w[i], "sequence", 0.9)
        if n.head < 0 or n.rel != "advmod" or t[n.head].pos != "VERB":
            continue
        if (
            w[i] == "впоследствии"
            and "Tense=Past" in t[n.head].feats
            and (not i or w[i - 1] not in _SCOPE)
        ):
            yield _Rule(i, i + 1, "позднее", "later", 0.95)
        if (
            w[i] == "ранее"
            and "Tense=Past" in t[n.head].feats
            and w[i + 1] != "чем"
            and (
                _feat(t[i + 1], "Case") != "Gen"
                or (n.head == i + 1 and "VerbForm=Part" in t[i + 1].feats)
            )
            and t[i + 1].pos not in {"NUM", "DET"}
            and (not i or t[i - 1].lemma not in _PERIODS)
            and (not i or w[i - 1] not in _SCOPE)
        ):
            yield _Rule(i, i + 1, "прежде", "earlier", 1.05)


def _linkers(t, w):
    for i, word in enumerate(w):
        if w[i : i + 2] in {("по", "итогам"), ("по", "результатам")} and i + 2 < len(t):
            if (
                t[i].head == i + 1
                and t[i + 1].rel == "obl"
                and t[i + 2].pos == "NOUN"
                and _feat(t[i + 2], "Case") == "Gen"
                and t[i + 2].head == i + 1
            ):
                yield _Rule(
                    i + 1,
                    i + 2,
                    "итогам" if w[i + 1] == "результатам" else "результатам",
                    "results",
                    1.05,
                )
        if w[i : i + 2] == ("в", "дальнейшем"):
            if (
                i + 2 < len(t)
                and t[i + 1].rel == "obl"
                and t[i + 1].head >= 0
                and "Tense=Past" in t[t[i + 1].head].feats
                and _feat(t[i + 2], "Case") != "Loc"
                and w[i + 2] not in {"же", "и"}
            ):
                yield _Rule(i, i + 2, "впоследствии", "later", 0.95)
        if (
            word == "согласно"
            and i + 1 < len(t)
            and t[i].head == i + 1
            and t[i + 1].lemma
            in {"договорённость", "договоренность", "план", "условие"}
            and _feat(t[i + 1], "Case") == "Dat"
            and _children(t, i + 1, "nmod")
        ):
            yield _Rule(i, i + 1, "по", "source", 1.1)


def _actor(t, *, prior=False):
    """Identify a single named subject. Do not recover a name from a pronoun."""
    root = next((i for i, n in enumerate(t) if n.rel == "root"), -1)
    if root < 0:
        return None
    h = t[root]
    if (
        h.pos != "VERB"
        or "Number=Sing" not in h.feats
        or not (
            "VerbForm=Fin" in h.feats
            or "Variant=Short" in h.feats
            and "Voice=Pass" in h.feats
        )
    ):
        return None
    subjects = _children(t, root, "nsubj")
    if len(subjects) != 1:
        return None
    i = subjects[0]
    subject = t[i]
    if (
        i >= root
        or "Case=Nom" not in subject.feats
        or "Number=Sing" not in subject.feats
    ):
        return None
    pronoun = subject.pos == "PRON" and subject.word.lower() in {"он", "она"}
    if not pronoun:
        if subject.pos not in {"NOUN", "PROPN"} or not re.fullmatch(
            r"[А-ЯЁ][а-яё]{2,36}", subject.word
        ):
            return None
        if subject.pos != "PROPN" and not any(
            y.is_known and (y.tag.grammemes & {"Name", "Surn"}) and y.tag.case == "nomn"
            for y in _morphology().parse(subject.word)
        ):
            return None
    for j, n in enumerate(t):
        if n.head != i or n.rel == "punct":
            continue
        if prior and n.rel in {"flat:name", "amod"} and n.pos in {"ADJ", "PROPN"}:
            continue
        return None
    if not prior and (
        i
        and t[i - 1].word[0].isupper()
        and len(t[i - 1].word) > 1
        or t[i + 1].word[0].isupper()
    ):
        return None
    gender = _feat(h, "Gender") or _feat(subject, "Gender")
    if gender not in {"Masc", "Fem"} or (
        "Person=" in h.feats and "Person=3" not in h.feats
    ):
        return None
    if pronoun and (gender == "Masc") != (subject.word.lower() == "он"):
        return None
    return i, root, subject.word, "он" if gender == "Masc" else "она"


def _rivals(t, i, start, stop, pronoun):
    """Exclude competing actors in the local antecedent window."""
    for k in range(start, stop):
        if k == i:
            continue
        n = t[k]
        if n.rel.startswith("nsubj") or n.word in {";", ":", "—", "–"}:
            return True
        if n.pos not in {"NOUN", "PROPN", "PRON"} or _feat(n, "Number") == "Plur":
            continue
        if pronoun == "он" and _feat(n, "Gender") == "Fem":
            continue
        if pronoun == "она" and _feat(n, "Gender") == "Masc":
            continue
        if n.pos == "PRON" and n.lemma in {"он", "она", "его", "её", "ее", "я", "ты"}:
            return True
        if n.pos == "PROPN":
            if n.head == i and n.rel == "flat:name":
                continue
            if (
                n.rel == "obl"
                and _feat(n, "Case") == "Loc"
                and "Animacy=Inan" in n.feats
                and any(
                    t[c].word.lower() in {"в", "на"} for c in _children(t, k, "case")
                )
            ):
                continue
            return True
        if "Animacy=Anim" in n.feats:
            return True
    return False


def _recover(t, old, prior):
    """Require the antecedent in the preceding sentence, adjacent to the gap."""
    if not prior or not t or t[-1].word != "." or len(t) > 46:
        return
    j, root, name, pronoun = prior
    if (
        len(old) - j > 42
        or _rivals(old, j, j + 1, len(old), pronoun)
        or "Tense=Past" not in old[root].feats
        or any(n.word in {":", ";", "—", "–", "?", "!"} for n in t)
        or any(n.rel.startswith(("nsubj", "csubj")) or n.pos == "PART" for n in t)
        or any(n.pos == "PRON" and n.lemma in {"я", "ты", "мы", "вы"} for n in old + t)
    ):
        return
    k = next((i for i, n in enumerate(t) if n.rel == "root"), -1)
    if k < 0 or k > 13:
        return
    h = t[k]
    if (
        h.pos != "VERB"
        or "Number=Sing" not in h.feats
        or "Tense=Past" not in h.feats
        or _feat(h, "Gender") != _feat(old[root], "Gender")
    ):
        return
    active = "VerbForm=Fin" in h.feats
    passive = "Variant=Short" in h.feats and "Voice=Pass" in h.feats
    if not active and not passive:
        return
    if any(
        n.pos in {"NOUN", "PROPN", "PRON"} and _feat(n, "Case") in {"Nom", ""}
        for n in t
    ):
        return
    helpers = _children(t, k, "aux")
    if helpers and (helpers != [k - 1] or t[k - 1].word not in {"был", "была"}):
        return
    pos = k - 1 if helpers else k
    if pos and (
        _rivals(t, -1, 0, pos, pronoun)
        or any(n.pos in {"VERB", "AUX", "PRON", "CCONJ", "SCONJ"} for n in t[:pos])
        or not any(n.head == k and n.rel == "obl" for n in t[:pos])
    ):
        return
    if not pos and not active or not pos and not t[pos].word.istitle():
        return
    verb = t[pos].word.lower()
    if not verb.isalpha() or not re.fullmatch("[а-яё]+", verb):
        return
    if passive and not helpers:
        verb = ("был" if pronoun == "он" else "была") + " " + verb
    yield _Rule(pos, pos + 1, pronoun + " " + verb, "recover", 1.6)


def _personal(t, old):
    """An overt name is never supplied for an unverified actor."""
    prior = _actor(old, prior=True)
    yield from _recover(t, old, prior)
    actor = _actor(t)
    if not actor:
        return
    i, k, name, pronoun = actor
    if (
        prior
        and prior[2:] == (name, pronoun)
        and t[i].pos != "PRON"
        and not _rivals(old, prior[0], prior[0] + 1, len(old), pronoun)
        and not _rivals(t, i, 0, i, pronoun)
        and len(old) - prior[0] < 42
        and not any(z.pos in {"PART", "VERB", "AUX", "SCONJ"} for z in t[:i])
        and t[i + 1].word.lower() not in {"же", "сам", "сама", "ведь", "лично", "тоже"}
    ):
        yield _Rule(i, i + 1, pronoun, "pronoun", 1.3)
    for j in range(k + 1, len(t) - 1):
        conn = t[j]
        if (
            conn.word.lower() not in {"где", "куда"}
            or t[j - 1].word != ","
            or conn.head <= j
            or conn.head - j > 5
            or t[conn.head].rel != "acl:relcl"
            or t[conn.head].head != j - 2
        ):
            continue
        predicate = t[conn.head]
        if (
            predicate.pos != "VERB"
            or "VerbForm=Fin" not in predicate.feats
            or "Tense=Past" not in predicate.feats
            or "Number=Sing" not in predicate.feats
            or _feat(predicate, "Gender") != _feat(t[k], "Gender")
            or _children(t, conn.head, "nsubj")
            or any(
                z.pos in {"NOUN", "PROPN", "PRON"} and "Case=Nom" in z.feats
                for z in t[j + 1 :]
            )
            or _rivals(t, i, i + 1, j - 2, pronoun)
        ):
            continue
        if not any(
            z.head == j - 2 and z.rel == "case" and z.word.lower() in {"в", "на"}
            for z in t
        ):
            continue
        yield _Rule(j, j + 1, conn.word + " " + pronoun, "where", 1.15)


def _forms(t):
    w = tuple(n.word.lower() for n in t)
    for rule in (
        _simple,
        _intro,
        _calendar,
        _counts,
        _cycles,
        _relative,
        _parallel,
        _intervals,
        _dated_passive,
        _place,
        _qualifiers,
        _analytic,
        _functional,
        _aspectual,
        _membership,
        _duration,
        _government,
        _adjuncts,
        _approx,
        _more,
        _holder,
        _necessity,
        _degree_bound,
        _definition,
        _concession,
        _salient_time,
        _linkers,
    ):
        yield from rule(t, w)
    yield from _quantities(t)
    yield from _lower_limit(t)


def _variants(text, folder):
    parser = _load("ru", (folder / "parser").resolve())
    hidden, _ = _protected(text)
    previous = ()
    stop = 0
    for off, s in sentences(text):
        old = (
            previous
            if not text[stop:off].strip() and "\n\n" not in text[stop:off]
            else ()
        )
        previous = ()
        stop = off + len(s)
        if len(s) > 1500 or not _RUS.search(s) or _MARKUP.search(s) or s.endswith("?"):
            continue
        spans = tuple(_TOKEN.finditer(s))
        if not 3 <= len(spans) <= 130:
            continue
        raw = tuple(m.group() for m in spans)
        lock = _frozen(raw)
        if lock is None:
            continue
        t = parser.parse(raw)
        if not t:
            continue
        if s.endswith(".") and not any(hidden[off : off + len(s)]):
            previous = t
        personal = () if any(hidden[off : off + len(s)]) else _personal(t, old)
        for rule in (*_forms(t), *personal):
            if not 0 <= rule.a < rule.b <= len(t) or lock.intersection(
                range(rule.a, rule.b)
            ):
                continue
            left = off + spans[rule.a].start()
            right = off + spans[rule.b - 1].end()
            new = rule.output
            if new.endswith(","):
                if rule.b >= len(t) or rule.b in lock or not t[rule.b].word.isalpha():
                    continue
                stop_ = off + spans[rule.b].end()
                new += text[right:stop_]
                right = stop_
            old = text[left:right]
            if (
                any(hidden[left:right])
                or not old[0].isalnum()
                or not old[-1].isalnum()
                or re.search(r"[.!?…]", old + new)
                or words(new) == words(old)
            ):
                continue
            if not rule.a and old[0].isupper() and new[0].islower():
                new = new[0].upper() + new[1:]
            yield Edit(left, right, new, rule.cost, "forms-" + rule.kind)


def edits(text: str, folder: Path) -> list[Edit]:
    """Return mutually selectable alternatives in original Unicode offsets."""
    if not text or not _RUS.search(text):
        return []
    last = defaultdict(lambda: -10000)
    chosen = {}
    tokens = words(text)
    budget = max(2, len(tokens) // 500)
    however = budget - tokens.count("однако")
    also = budget - len(re.findall(r"\bа\s+также\b", text, re.I))
    for e in sorted(
        _variants(text, Path(folder)), key=lambda e: (e.start, e.cost, e.text)
    ):
        key = (e.start, e.end, e.text)
        if key in chosen:
            continue
        to_however = e.kind == "forms-contrast" and e.text.lower() == "однако"
        if to_however and however <= 0 or e.kind == "forms-additive" and also <= 0:
            continue
        distance = {
            "forms-year-case": 500,
            "forms-more": 950,
            "forms-additive": 900,
            "forms-repeat": 630,
            "forms-alternative": 1250,
            "forms-goal": 1200,
            "forms-contrast": 850,
            "forms-relative": 250,
            "forms-focus": 550,
            "forms-elliptic": 650,
            "forms-analytical": 640,
            "forms-pronoun": 510,
            "forms-recover": 690,
            "forms-where": 460,
            "forms-definition": 1600,
            "forms-concession": 1700,
            "forms-example": 1100,
            "forms-effect": 1900,
            "forms-cycle": 520,
            "forms-sequence": 710,
            "forms-century": 420,
        }.get(e.kind, 120)
        if 0 < e.start - last[e.kind] < distance:
            continue
        chosen[key] = e
        however -= int(to_however)
        also -= int(e.kind == "forms-additive")
        last[e.kind] = e.start
    return list(chosen.values())
