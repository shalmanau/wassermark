"""Experimental writer-side Russian structural alternatives (S194-D).

Move only between renderings of one syntactic unit, without modifying a fact
or choosing any of the user's bits here. Neither equivalence nor naturalness
is guaranteed by a dependency parse. See research/dense194 for failure cases.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from .meaning_care import Care
import re
from .meaning_constructions import _frozen, _children, _role, _Rule, _feat
from .meaning_editor import local_edit, sentences
from .meaning_flex import _RUS, _SKIP, _SCOPE
from .meaning_forms import (
    _repeat,
    _other_antecedent,
    _ambiguous_agent,
    _adjectival,
    _present_context,
    _nominal,
)
from .meaning_linearize import _topology
from .meaning_syntax import _TOKEN, _load, _agreement, _inflect, _morphology
from .meaning_text import Edit, words


_HEAVY = {"acl", "advcl", "ccomp", "xcomp", "parataxis", "fixed", "flat", "appos", "nummod"}
_STOP = {
    "ни",
    "не",
    "только",
    "лишь",
    "вместе",
    "как",
    "также",
    "так",
    "между",
    "включая",
    "соответственно",
    "сравнению",
    "сразу",
    "обе",
    "оба",
    "всех",
    "своих",
    "свои",
    "друг",
    "обоих",
    "обеих",
    "поочерёдно",
}
_NOMINAL = {"NOUN", "ADJ", "PROPN", "ADP"}


def _text(t, a, b):
    return " ".join(n.word for n in t[a:b])


def _capital(value):
    return value[0].upper() + value[1:]


def _lower(t, i, value):
    if i or t[i].pos == "PROPN" or t[i].named or value.split()[0].isupper():
        return value
    return value[0].lower() + value[1:]


def _constituents(t, fan, spans):
    """Two complete, adjacent, non-scope-bearing noun phrases."""
    for i, c in enumerate(t):
        if c.rel != "cc" or not i or c.word != "и" or c.head <= i:
            continue
        j = c.head
        right = t[j]
        k = right.head
        if not (0 <= k < i and right.rel == "conj" and spans[k] and spans[j]):
            continue
        left = t[k]
        if (
            left.pos not in ("NOUN", "PROPN", "ADJ")
            or right.pos != left.pos
            or not _feat(left, "Case")
            or _feat(left, "Case") != _feat(right, "Case")
            or _role(left) not in ("obj", "iobj", "nsubj", "nmod", "obl", "amod")
            or left.head < 0
            or len(_children(t, k, "conj")) != 1
            or _children(t, j, "conj")
            or any(t[p].pos in ("PART", "CCONJ") for p in fan[k])
        ):
            continue
        a, b = spans[k]
        d, e = spans[j]
        while a < k and t[a].word in (",", ";"):
            a += 1
        while b > j + 1 and t[b - 1].word in (",", ";", "."):
            b -= 1
        while e > j + 1 and t[e - 1].word in (",", ";", "."):
            e -= 1
        if d != i or b != e or b - a > 15 or min(i - a, b - i - 1) < 1:
            continue
        if any(n.word.lower() in _STOP or _SCOPE.fullmatch(n.word) for n in t[max(a - 5, 0) : b + 1]):
            continue
        if any((n.pos not in _NOMINAL or _role(n) in _HEAVY) for n in t[a:i] + t[i + 1 : b]):
            continue
        if a and (
            t[a - 1].pos in ("DET", "ADJ", "NUM", "ADP", "PROPN", "PART")
            or t[a - 1].word in ("—", "–", "-", "/")
        ):
            continue
        if (
            b < len(t)
            and t[b].pos in ("NOUN", "PROPN", "ADJ", "NUM", "DET", "PART")
            and left.pos != "ADJ"
        ):
            continue
        if any(n.rel == "amod" and _feat(n, "Number") != _feat(t[n.head], "Number") for n in t[a:b]):
            continue
        if left.pos == "ADJ" and not (
            i - k == 1
            and j == i + 1
            and _feat(left, "Number") == _feat(right, "Number")
            and _feat(left, "Gender") == _feat(right, "Gender")
            and t[left.head].pos == "NOUN"
            and left.head == b
        ):
            continue
        if left.pos == "PROPN" and not (
            left.rel == "obl" and _feat(left, "Animacy") == "Inan" and i == k + 1 and b == j + 1
        ):
            continue
        left_mod = tuple(_role(t[v]) for v in fan[k] if _role(t[v]) in ("amod", "nmod"))
        right_mod = tuple(_role(t[v]) for v in fan[j] if _role(t[v]) in ("amod", "nmod"))
        if (
            left.head >= 0
            and t[left.head].pos == "NOUN"
            and (
                t[left.head].lemma
                in (
                    "количество",
                    "число",
                    "ряд",
                    "пара",
                    "часть",
                    "группа",
                    "большинство",
                    "меньшинство",
                    "масса",
                    "десяток",
                    "сотня",
                    "тысяча",
                    "миллион",
                    "миллиард",
                )
                or any(p.tag.POS == "NUMR" for p in _morphology().parse(t[left.head].word))
                or any(t[p].pos == "NUM" for p in fan[left.head])
            )
        ):
            continue
        if a and (_adjectival(t[a - 1].word) or t[a - 1].pos == "NOUN" and not _nominal(t[a - 1])):
            continue
        if _children(t, k, "case") and not _children(t, j, "case") and i - a == 2 and b - i == 2:
            continue
        if (
            not _children(t, k, "case")
            and a
            and t[a - 1].pos in ("VERB", "AUX")
            and "VerbForm=Part" in t[a - 1].feats
        ):
            continue
        if ("nmod" in left_mod) != ("nmod" in right_mod):
            continue
        if "amod" in left_mod and "amod" not in right_mod:
            continue
        if left.pos == "NOUN" and (not _nominal(left) or not _nominal(right)):
            continue
        if (
            _role(left) == "nmod"
            and t[left.head].rel in ("obl", "nmod")
            and "Case=Loc" in t[left.head].feats
        ):
            continue
        if _role(left) == "nsubj" and _feat(t[left.head], "Number") != "Plur":
            continue
        if any(n.word.istitle() and n.pos != "PROPN" for n in t[a + 1 : b]):
            continue
        left_case = _children(t, k, "case")
        right_case = _children(t, j, "case")
        if left_case and left_case != [a] or right_case and right_case != [i + 1]:
            continue
        if right_case and not left_case:
            continue
        if left_case and right_case and t[a].lemma != t[i + 1].lemma:
            continue
        yield a, b, i, k, j, bool(left_case), bool(right_case)


def _parallel(t, fan, spans):
    for a, b, i, k, j, lp, rp in _constituents(t, fan, spans):
        left = _lower(t, a, _text(t, a, i))
        right = _text(t, i + 1, b)
        prep = _repeat(t[a].word.lower(), t[i + 1].word.lower()) if lp and not rp else None
        if lp and not rp and not prep:
            continue
        take = prep + " " + right if prep else right
        if prep:
            yield _Rule(a, b, left + " и " + take, "shared", 1.3)
        if b - a >= 4 or lp:
            yield _Rule(a, b, "как " + left + ", так и " + take, "both", 1.6)
            if t[k].pos != "ADJ":
                yield _Rule(a, b, left + ", а также " + right, "plus", 1.5)
            if prep and t[k].pos != "ADJ":
                yield _Rule(a, b, left + ", а также " + take, "plus-repeat", 1.65)


def _listpieces(t, fan, spans):
    """Recognize flat nominal series without inferring their ordering."""
    for k, left in enumerate(t):
        roots = [k] + _children(t, k, "conj")
        if not (3 <= len(roots) <= 8 and roots == sorted(roots) and all(spans[p] for p in roots)):
            continue
        if left.pos not in ("NOUN", "PROPN") or _role(left) not in (
            "obj",
            "iobj",
            "nsubj",
            "nmod",
            "obl",
        ):
            continue
        if (
            left.head < 0
            or _feat(left, "Case") == ""
            or _role(left) == "nsubj"
            and _feat(t[left.head], "Number") != "Plur"
        ):
            continue
        a, b = spans[k]
        while b > roots[-1] + 1 and t[b - 1].word in (",", ".", ";"):
            b -= 1
        if b - a > 28 or not (a <= k and b > roots[-1]):
            continue
        if any(t[p].pos != left.pos or _feat(left, "Case") != _feat(t[p], "Case") for p in roots):
            continue
        if any(n.word.lower() in _STOP or _SCOPE.fullmatch(n.word) for n in t[max(a - 5, 0) : b + 1]):
            continue
        if a and (
            t[a - 1].pos in ("DET", "ADJ", "NUM", "ADP", "PROPN", "PART")
            or t[a - 1].word in ("—", "–", "-", "/")
        ):
            continue
        if b < len(t) and t[b].pos not in ("CCONJ", "AUX", "PUNCT", "VERB", "ADV", "ADP"):
            continue
        if any(y.pos not in _NOMINAL and y.word not in ("и", ",") or _role(y) in _HEAVY for y in t[a:b]):
            continue
        if any(_children(t, p, "conj") for p in roots[1:]):
            continue
        if len([n for n in t[a:b] if n.rel == "conj"]) != len(roots) - 1:
            continue
        if any(t[p].pos == "NOUN" and not _nominal(t[p]) for p in roots):
            continue
        punc = [p for p in range(a, b) if t[p].word in (",", "и")]
        if len(punc) != len(roots) - 1 or any(t[p].word != "," for p in punc[:-1]):
            continue
        slots = list(zip((a, *(p + 1 for p in punc)), (*punc, b)))
        if any(not x <= r < y or y - x > 6 for r, (x, y) in zip(roots, slots)):
            continue
        if any(m.rel == "amod" and _feat(m, "Number") != _feat(t[m.head], "Number") for m in t[a:b]):
            continue
        if any(_children(t, r, "nmod") for r in roots) and not all(
            _children(t, r, "nmod") for r in roots
        ):
            continue
        if _children(t, k, "amod") and not all(_children(t, p, "amod") for p in roots):
            continue
        yield slots, punc, roots


def _series(t, fan, spans):
    """Final linking options and distributed prepositions for a series."""
    for slots, punc, roots in _listpieces(t, fan, spans):
        last = punc[-1]
        if t[last].word == ",":
            yield _Rule(last - 1, last + 1, t[last - 1].word + " и", "series-last", 1.3)
        else:
            yield _Rule(last - 1, last + 1, t[last - 1].word + ", а также", "series-plus", 1.4)
        if len(roots) > 4:
            continue
        parts = [_text(t, x, y) for x, y in slots]
        preps = [_children(t, p, "case") for p in roots]
        a = slots[0][0]
        b = slots[-1][1]
        if preps[0] != [a] or t[a].word.lower() not in (
            "в",
            "из",
            "на",
            "по",
            "о",
            "об",
            "к",
            "для",
            "с",
        ):
            continue
        if not any(preps[1:]):
            additions = [_repeat(t[a].word.lower(), part.split()[0].lower()) for part in parts[1:]]
            if not all(additions):
                continue
            outputs = [parts[0], *(p + " " + part for p, part in zip(additions, parts[1:]))]
        elif all(ps == [x] and t[x].lemma == t[a].lemma for ps, (x, y) in zip(preps, slots)):
            outputs = [parts[0], *(part.split(" ", 1)[1] for part in parts[1:])]
        else:
            continue
        first = ", ".join(outputs[:-1])
        yield _Rule(a, b, first + " и " + outputs[-1], "series-prep", 1.4)
        if all(len(x.split()) > 1 for x in outputs):
            yield _Rule(a, b, first + ", а также " + outputs[-1], "series-prep-plus", 1.55)


def _clauses(t, fan, spans):
    """Restore an unambiguous repeated auxiliary. Preserve tense and aspect."""
    for i, c in enumerate(t):
        if (
            i < 2
            or c.rel != "cc"
            or c.word != "и"
            or c.head <= i
            or c.head > i + 4
            or t[i - 1].word == ","
        ):
            continue
        j = c.head
        right = t[j]
        k = right.head
        if not 1 <= k < i or right.rel != "conj" or right.pos != "VERB":
            continue
        left = t[k]
        if left.pos != "VERB" or _children(t, k, "conj") != [j] or _children(t, j, "conj"):
            continue
        if any(
            n.word.lower() in _STOP or _SCOPE.fullmatch(n.word) or n.pos in ("SCONJ", "PART")
            for n in t[max(0, k - 4) : j + 1]
        ):
            continue
        if any(_role(t[p]) in ("nsubj", "csubj", "mark", "advcl") or t[p].pos == "PART" for p in fan[j]):
            continue
        if any(
            _feat(left, k0) != _feat(right, k0)
            for k0 in ("Number", "Gender", "Tense", "Voice", "VerbForm", "Aspect")
        ):
            continue
        if (
            _feat(right, "Voice") == "Pass"
            and _feat(right, "Tense") == "Past"
            and _feat(right, "Variant") == "Short"
        ):
            aux = _children(t, k, "aux")
            if aux != [k - 1] or t[k - 1].lemma != "быть" or _feat(t[k - 1], "Tense") != "Past":
                continue
            if len(_children(t, k, "nsubj")) != 1:
                continue
            if not _children(t, j, "aux") and j == i + 1 and i - k >= 3 and _children(t, j, "obl"):
                yield _Rule(i, i + 1, "и " + t[k - 1].word.lower(), "repeat-aux", 1.35)
            if _children(t, j, "aux") == [i + 1] and t[i + 1].word == t[k - 1].word:
                yield _Rule(i, i + 2, "и", "share-aux", 1.3)
        elif _feat(right, "VerbForm") in ("Fin", "Inf") and _feat(right, "Aspect") == "Imp":
            if len(_children(t, k, "obj")) != 1 or len(_children(t, j, "obj")) != 1:
                continue
            if i - k < 2 or j != i + 1 or t[i - 1].pos not in ("NOUN", "PROPN"):
                continue
            if any(
                _role(t[p]) in ("mark", "advcl", "conj", "cc", "aux") or t[p].pos == "PART"
                for p in fan[k]
                if p != j
            ):
                continue
            if any(n.word.lower() in ("затем", "потом", "после", "кроме", "также", "вместе") for n in t):
                continue
            yield _Rule(i - 1, i + 1, t[i - 1].word + ", а также", "actions", 1.55)


def _partforms(t, fan, spans):
    """Render a dependent finite verb or participle as a word-form tuple."""
    for h, v in enumerate(t):
        if v.rel not in ("acl", "acl:relcl") or v.pos != "VERB" or v.head < 0 or not spans[h]:
            continue
        noun = t[v.head]
        if (
            noun.pos not in ("NOUN", "PROPN")
            or noun.rel == "conj"
            or "Abbr=Yes" in noun.feats
            or not _nominal(noun)
        ):
            continue
        if not noun.word.islower() and not (noun.word.istitle() and noun.pos == "PROPN"):
            continue
        if any(
            _role(t[z]) in ("conj", "cc", "mark", "advcl", "parataxis", "ccomp") or t[z].pos == "PART"
            for z in fan[h]
        ):
            continue
        if any(_role(t[z]) in ("conj", "nummod") for z in fan[v.head]):
            continue
        if _other_antecedent(t, v.head) or _ambiguous_agent(t, h, noun):
            continue
        agreement = _agreement(noun)
        if not agreement:
            continue
        num, case = agreement
        if _feat(v, "Tense") == "Pres" and not _present_context(t, noun.head):
            continue
        plural = {"plur"} if "plur" in num else {"sing"}
        rel = _inflect("который", {"ADJF", "nomn"}, {"ADJF", "nomn"} | num)
        if not rel:
            continue
        a, b = spans[h]
        if a < h and t[a].word == ",":
            a += 1
        if b > h + 1 and t[b - 1].word in (",", ";", "!", "?", "…", "."):
            b -= 1
        if (
            b - a > 18
            or b - h < 2
            or any(
                n.pos in ("SCONJ", "PART")
                or n.pos == "PUNCT"
                and n.word != ","
                or n.pos == "VERB"
                and n != v
                for n in t[a:b]
            )
        ):
            continue
        if v.lemma in ("быть", "смочь", "мочь") or _SCOPE.fullmatch(t[h].word):
            continue
        post = v.head < h
        if post and not (v.head + 2 == a and t[a - 1].word == ","):
            continue
        if not post and b != v.head:
            continue
        passive = _feat(v, "Voice") == "Pass"
        tense = _feat(v, "Tense")
        if tense not in ("Past", "Pres"):
            continue
        if passive and (tense != "Past" or _adjectival(v.word)):
            continue
        part = finite = None
        if v.rel == "acl" and _feat(v, "VerbForm") == "Part":
            if (
                a != h
                or "Variant=Short" in v.feats
                or any(z.lemma == "который" for z in t[max(a - 8, 0) : b + 4])
            ):
                continue
            part = v.word
            if passive:
                aux = _inflect("был", {"VERB", "past"}, {"VERB", "past"} | num)
                shrt = _inflect(
                    v.word, {"PRTF", "past", "pssv", "perf"} | case | num, {"PRTS", "past", "pssv"} | num
                )
                if aux and shrt:
                    finite = aux + " " + shrt
            elif tense == "Past":
                finite = _inflect(
                    v.word, {"PRTF", "past", "actv"} | case | num, {"VERB", "past", "indc"} | num
                )
            else:
                finite = _inflect(
                    v.word,
                    {"PRTF", "pres", "actv"} | case | num,
                    {"VERB", "pres", "indc", "3per"} | plural,
                )
        elif (
            v.rel == "acl:relcl"
            and t[a].word.lower() == rel
            and t[a].head == h
            and _role(t[a]) == "nsubj"
        ):
            finite = _text(t, a + 1, h + 1)
            if passive and h == a + 2 and t[h - 1].lemma == "быть" and "Tense=Past" in t[h - 1].feats:
                part = _inflect(
                    v.word, {"PRTS", "past", "pssv", "perf"} | num, {"PRTF", "past", "pssv"} | num | case
                )
            elif h == a + 1 and tense == "Past":
                part = _inflect(
                    v.word, {"VERB", "past", "indc"} | num, {"PRTF", "past", "actv"} | num | case
                )
            elif h == a + 1 and tense == "Pres":
                part = _inflect(
                    v.word,
                    {"VERB", "pres", "indc", "3per"} | plural,
                    {"PRTF", "pres", "actv"} | num | case,
                )
        if not part or not finite:
            continue
        if post:
            if v.rel == "acl":
                yield _Rule(a, h + 1, rel + " " + finite, "finite", 1.2)
            else:
                yield _Rule(a, h + 1, part, "part", 1.2)
        if (
            noun.pos != "NOUN"
            or not noun.word.islower()
            or b - a > 6
            or any(n.pos in ("PUNCT", "CCONJ") for n in t[a:b])
            or any(x != h and _role(t[x]) not in ("punct", "case") for x in fan[v.head])
        ):
            continue
        modifier = part.lower() + " " + _text(t, h + 1, b)
        if post:
            if b < len(t) and t[b].word in (".", ";"):
                yield _Rule(v.head, b, modifier + " " + noun.word, "before", 1.4)
        elif v.head + 1 < len(t) and t[v.head + 1].word in (".", ";"):
            yield _Rule(a, v.head + 1, noun.word + ", " + modifier, "after", 1.3)
            yield _Rule(
                a,
                v.head + 1,
                noun.word + ", " + rel + " " + finite + " " + _text(t, h + 1, b),
                "after-finite",
                1.45,
            )


def _collapsed(t, a, b):
    """Replace one connected subphrase with one vertex and compare attachments."""

    def index(k):
        return k if k < a else a if k < b else k + 1 - (b - a)

    internal = []
    outside = []
    for i, n in enumerate(t):
        if a <= i < b:
            if not a <= n.head < b:
                internal.append((index(n.head), n.rel, n.pos, n.feats))
        elif n.pos != "PUNCT":
            outside.append((index(n.head), n.rel, n.pos, n.feats, n.lemma))
    if len(internal) != 1:
        return None
    return tuple(outside), internal[0]


def _region(seq, a, b):
    start = next((k for k, m in enumerate(seq) if m.start() == a), None)
    stop = next((k + 1 for k, m in enumerate(seq) if m.end() == b), None)
    if start is not None and stop is not None and start < stop:
        return start, stop


def _quotations(text, blocked):
    """Treat possible quoted blocks lost in a flat export conservatively.

    A first-person paragraph after a quote or a reporting colon can be
    unmarked direct speech. This heuristic cannot recover absent markup.
    """
    person = re.compile(r"(?i)\b(?:я|мы|вы|ты|нас|вас|нам|мне|меня|мой|наш\w*|вам|твой|тебе)\b")
    paragraphs = list(re.finditer(r"[^\n]+", text))
    first_person = sum(bool(person.search(m[0])) for m in paragraphs)
    outside = first_person and 6 * first_person <= len(paragraphs)
    for m in paragraphs:
        before = text[max(0, m.start() - 250) : m.start()].rstrip()
        if not (outside or before.endswith(":") or re.search(r'[»”"]\s*[.!?…]?$', before)):
            continue
        if person.search(m[0]):
            blocked[m.start() : m.end()] = b"\1" * len(m[0])


def _single_boundary(t, a, b):
    """External dependents must attach to the same head as the outward arc."""
    roots = [k for k in range(a, b) if not a <= t[k].head < b]
    if len(roots) != 1:
        return False
    return all(
        not a <= x.head < b or x.head == roots[0]
        for k, x in enumerate(t)
        if not a <= k < b and x.pos != "PUNCT"
    )


def _lexical_hinge(t, r, op, bank, direct, reverse):
    """Check that the changed head is not a title, unit or ambiguous predicate."""
    a, b = r
    start = next(k for k in range(a, b) if not a <= t[k].head < b)
    x = t[start]
    parent = t[x.head] if x.head >= 0 else None
    children = [n for n in t if n.head == start]
    left = t[a - 1] if a else None
    right = t[b] if b < len(t) else None
    if (left and left.word in ("-", "—", "–", "/")) or (right and right.word in ("-", "—", "–", "/")):
        return False
    if x.pos == "ADV":
        if right and right.pos == "PUNCT" or left and left.word == ",":
            return False
        if x.rel != "advmod" or not parent or parent.pos != "VERB":
            return False
        if any(n.pos in ("PART", "CCONJ") for n in children):
            return False
        if len(op.new.split()) == 1 and min(direct, reverse) < 0.5:
            return False
        if len(op.new.split()) > 1 and start != 0 and min(direct, reverse) < 0.64:
            return False
    elif x.pos == "CCONJ":
        if not parent or parent.rel != "conj" or parent.head < 0:
            return False
        first = t[parent.head]
        if first.pos != parent.pos or parent.pos not in ("NOUN", "ADJ", "VERB"):
            return False
        if any(_feat(parent, key) != _feat(first, key) for key in ("Case", "Tense", "VerbForm")):
            return False
        if left and left.word == ",":
            return False
    elif x.pos == "ADJ":
        if not parent or parent.pos != "NOUN" or not parent.word.islower() or parent.named:
            return False
        if x.rel != "amod" or "Animacy=Inan" not in parent.feats or not _nominal(parent):
            return False
        if any(_feat(x, f) != _feat(parent, f) for f in ("Number", "Case")):
            return False
        if left and left.pos == "ADP" and len(left.word) == 1 and op.new[:1] in "аеиоуыэюяё":
            return False
        if min(direct, reverse) < 0.72 and not bank.bi(op.new.lower(), parent.word.lower()):
            return False
    elif x.pos == "NOUN":
        if min(direct, reverse) < 0.6 or parent and parent.pos in ("NOUN", "PROPN"):
            return False
        if any(_role(n) in ("nmod", "nummod", "acl", "conj", "appos", "flat", "fixed") for n in children):
            return False
        if any(n and n.pos in ("NUM", "NOUN", "PROPN", "ADJ") for n in (left, right)):
            return False
        if not _nominal(x) or x.named:
            return False
    elif x.pos == "VERB":
        if _feat(x, "VerbForm") != "Fin" or x.rel not in ("root", "conj", "advcl", "ccomp"):
            return False
        if _feat(x, "Mood") != "Ind":
            return False
        if min(direct, reverse) < 0.68 and not (
            direct >= 0.56 and reverse > 0.8 and not any(_role(n) == "ccomp" for n in children)
        ):
            return False
        if any(
            _role(n) in ("xcomp", "cop", "aux", "parataxis") or _feat(n, "Case") == "Ins"
            for n in children
        ):
            return False
        for n in children:
            if _role(n) != "nsubj":
                continue
            if any(
                _feat(n, key) and _feat(x, key) and _feat(n, key) != _feat(x, key)
                for key in ("Number", "Gender")
            ):
                return False
        if any(n.lemma in ("среди", "число") for n in t[max(a - 6, 0) : b]):
            return False
    elif x.pos in ("ADP", "SCONJ"):
        if min(direct, reverse) < 0.64 or not parent:
            return False
    return True


def _structural_hinge(t, rule):
    """Require a single syntactic owner for each changed construction."""
    a, b = rule.a, rule.b
    if rule.kind in ("finite", "part", "before", "after", "after-finite"):
        v = t[b - 1] if rule.kind in ("finite", "part") else None
        if rule.kind in ("before", "after", "after-finite") and b - a > 5:
            return False
        if v:
            if v.head < 0 or t[v.head].pos != "NOUN":
                return False
            if (
                b < len(t)
                and t[b].pos in ("NOUN", "ADJ", "PROPN")
                and _feat(t[b], "Case") == _feat(v, "Case")
            ):
                return False
            if _feat(v, "Voice") == "Pass" and not any(
                n.pos in ("AUX", "VERB") and "Tense=Past" in n.feats and "VerbForm=Fin" in n.feats
                for n in t
            ):
                return False
        if sum("VerbForm=Part" in n.feats for n in t) > 1:
            return False
        if any(n.word in ("«", "»", "—", ":") for n in t[max(a - 5, 0) : b + 4]):
            return False
        return True
    if any(n.word.lower() in ("как", "также", "так", "ещё", "только", "или", "либо", "между") for n in t):
        return False
    if rule.kind.startswith("series-"):
        return not any(n.word in ("«", "»", "—", ":") for n in t[max(0, a - 5) : b + 4])
    if any(n.pos == "PROPN" or n.word.istitle() for n in t[max(1, a - 5) : a]):
        return False
    if a and t[a - 1].word in (",", ";", ":", "или", "и", "а"):
        return False
    if b < len(t) and t[b].word in ("и", "или", ":", "«"):
        return False
    if rule.kind in ("both", "plus", "plus-repeat", "shared"):
        roots = [n for n in t[a:b] if not a <= n.head < b and n.pos != "PUNCT"]
        if len(roots) != 1:
            return False
        head = roots[0]
        if _role(head) not in ("obj", "iobj", "obl") or head.head < 0 or t[head.head].pos != "VERB":
            return False
        if rule.kind == "both" and t[a].pos != "ADP":
            return False
    return True


def _echo(text, e, appeared):
    original = words(text[e.start : e.end])
    target = words(e.text)
    if e.kind.startswith("expand-lex-"):
        phrase = " ".join(target)
    elif "а также" in e.text.lower():
        phrase = "а также"
    else:
        return False
    if not phrase or phrase == " ".join(original):
        return False
    prior = text[max(0, e.start - 450) : e.start]
    after = text[e.end : e.end + 450]
    if re.search(r"(?<!\w)" + re.escape(phrase) + r"(?!\w)", prior + " " + after, re.I):
        return True
    if any(abs(e.start - p) < (1100 if " " in phrase else 650) for p in appeared.get(phrase, ())):
        return True
    appeared.setdefault(phrase, []).append(e.start)
    return False


def _lexical(text, folder, block, parser, care, strict):
    from . import meaning_substitute as sub
    from .meaning_native import _resources

    if not (folder / sub.FILE).is_file() or not (folder / "graph.json").is_file():
        return
    bank = sub._load(folder)
    graph = _resources(folder).graph
    frames = list(sentences(text))
    try:
        for op in sub._options(text, bank, graph, floor=1.69):
            if any(block[op.start : op.end]) or not (sub._guard(op, graph) and sub._safe(op, graph)):
                continue
            if op.old.lower() in (
                "вместе",
                "совместно",
                "более",
                "больше",
                "менее",
                "меньше",
            ) or "сегодня" in words(op.old) + words(op.new):
                continue
            if not care.valid(Edit(op.start, op.end, op.new, 1.5, "substitute")):
                continue
            if op.left and op.left[-1] in ("не", "ни", "отнюдь", "до", "в", "во", "при", "к", "по", "на"):
                continue
            if not op.right or op.right[0] in (";", ".", "-", "—", "?", "!"):
                continue
            if op.right[:2] in (("с", "тем"), ("с", "этим"), ("с", "ним"), ("с", "ней")):
                continue
            if any(
                z in op.left[-2:] + op.right[:2] for z in ("не", "ни", "же", "ли", "или", "также", "бы")
            ):
                continue
            if len(op.new) > 30 or len(op.old) > 30:
                continue
            if (
                len(op.new) == len(op.old)
                and sum(x != y for x, y in zip(op.old.lower(), op.new.lower())) <= 1
            ):
                continue
            direct = sub._risk(bank, graph, op, sub._context(bank, op))
            if direct < 0.29:
                continue
            if direct >= 0.70 and sub._compatible(bank, op, graph) and sub._attested(bank, op, graph):
                continue
            back = replace(
                op,
                old=op.new,
                new=op.old,
                edge=replace(op.edge, old=tuple(op.edge.new.split()), new=" ".join(op.edge.old)),
            )
            reverse = sub._risk(bank, graph, back, sub._context(bank, back))
            if reverse < 0.57:
                continue
            frame = next(((k, m) for k, m in frames if k <= op.start < op.end <= k + len(m)), None)
            if frame is None:
                continue
            off, s = frame
            if len(s) > 1000 or _SKIP.search(s):
                continue
            if "\n" in s:
                line = s[s.rfind("\n", 0, op.start - off) + 1 :].split("\n", 1)[0]
                if len(words(line)) < 6 or not line.endswith((".", "!", "?")):
                    continue
            lo, hi = op.start - off, op.end - off
            target = s[:lo] + op.new + s[hi:]
            x = tuple(_TOKEN.finditer(s))
            y = tuple(_TOKEN.finditer(target))
            if not 4 <= len(x) <= 100:
                continue
            r = _region(x, lo, hi)
            q = _region(y, lo, lo + len(op.new))
            if not r or not q or r[0] != q[0]:
                continue
            t = parser.parse(tuple(m[0] for m in x))
            if not t:
                continue
            shape = _collapsed(t, *r)
            if not shape:
                continue
            if strict and not _lexical_hinge(t, r, op, bank, direct, reverse):
                continue
            head, link, pos, features = shape[1]
            if pos not in ("ADJ", "NOUN", "ADV", "VERB", "CCONJ", "ADP", "SCONJ"):
                continue
            if pos not in ("ADV", "CCONJ", "SCONJ") and (direct < 0.42 or reverse < 0.61):
                continue
            if link in ("flat", "appos", "fixed", "compound", "nsubj:pass"):
                continue
            if pos in ("NOUN", "ADJ", "VERB") and not sub._compatible(bank, op, graph):
                continue
            if pos == "NOUN" and (
                direct < 0.54
                or reverse < 0.65
                or "Animacy=Anim" in features
                or any(
                    n.head == r[0] and n.rel in ("amod", "appos", "flat:name", "flat", "fixed") for n in t
                )
            ):
                continue
            if pos == "VERB" and (
                op.left
                and op.left[-1] in ("уже", "еще", "ещё", "только")
                or op.right
                and op.right[0] in ("обратно", "назад")
            ):
                continue
            if pos == "VERB" and (
                direct < 0.53
                or "VerbForm=Part" in features
                or op.left
                and op.left[-1] in ("мог", "могли", "могла")
            ):
                continue
            if pos == "ADJ" and (direct < 0.63 or head < 0 or t[head].pos != "NOUN"):
                continue
            if pos == "ADP" and (head < 0 or t[head].pos != "NOUN" or "Case=Gen" not in t[head].feats):
                continue
            if pos == "SCONJ" and (link != "mark" or op.edge.count < 80):
                continue
            if pos == "CCONJ" and (
                link != "cc" or any(n.word in {"или", "либо"} for n in t[: r[0]] + t[r[1] :])
            ):
                continue
            if (
                pos == "ADV"
                and op.old.lower() == "сначала"
                and any(n.lemma in ("затем", "потом", "после") for n in t[r[0] + 1 :])
            ):
                continue
            if pos == "ADV" and (head < 0 or t[head].pos not in ("VERB", "AUX") or op.edge.count < 20):
                continue
            if pos == "ADV" and (op.right[0].isdigit() or direct < 0.44 and len(op.new.split()) == 1):
                continue
            if (
                pos == "ADV"
                and link == "advmod"
                and any(
                    n.word.lower() in ("пока", "только", "прежде", "уже", "сначала", "лишь", "сразу")
                    for n in t[max(0, r[0] - 2) : r[0]]
                )
            ):
                continue
            u = parser.parse(tuple(m[0] for m in y))
            if not u:
                continue
            if strict and not (_single_boundary(t, *r) and _single_boundary(u, *q)):
                continue
            other = _collapsed(u, *q)
            if not other or other[0] != shape[0]:
                continue
            if shape[1] != other[1]:
                new_head, new_link, new_pos, new_feats = other[1]
                if (
                    pos != "ADV"
                    or head != new_head
                    or link != "advmod"
                    or new_link not in ("advmod", "obl", "discourse")
                ):
                    continue
                if op.edge.count < 40 or op.edge.trust < 1.75 or len(op.new.split()) < 2:
                    continue
                if new_link == "discourse" and lo != 0:
                    continue
                if new_link != "discourse" and direct < 0.44:
                    continue
            yield Edit(
                op.start,
                op.end,
                op.new,
                1.35 + (1 - min(direct, reverse)) * 1.2,
                "expand-lex-" + pos.lower(),
            )
    finally:
        graph.parse.cache_clear()


def _edits(text, folder, strict):
    from .meaning_native import _protected_blocks

    parser = _load("ru", (folder / "parser").resolve())
    blocked = _protected_blocks(text)
    care = Care(text)
    if strict:
        _quotations(text, blocked)
    yield from _lexical(text, folder, blocked, parser, care, strict)
    for off, s in sentences(text):
        if _SKIP.search(s) or not _RUS.search(s) or len(s) > 1100:
            continue
        matches = tuple(_TOKEN.finditer(s))
        seq = tuple(m[0] for m in matches)
        if not 4 <= len(seq) <= 100 or seq[-1] in ("?", "!") or (locked := _frozen(seq)) is None:
            continue
        t = parser.parse(seq)
        if not t:
            continue
        fan, spans = _topology(t)
        for propose in (_parallel, _partforms, _series, _clauses):
            for r in propose(t, fan, spans):
                if not 0 <= r.a < r.b <= len(t) or locked.intersection(range(r.a, r.b)):
                    continue
                if strict and not _structural_hinge(t, r):
                    continue
                a, b = matches[r.a].start(), matches[r.b - 1].end()
                if any(blocked[off + a : off + b]) or re.search(r"[^\S ]|  ", s[a:b]):
                    continue
                v = _capital(r.output) if not a else r.output
                target = s[:a] + v + s[b:]
                e = local_edit(s, target, off, "expand-" + r.kind, r.cost)
                if not e:
                    continue
                check = {
                    "finite": "forms-relative",
                    "part": "forms-participle",
                    "before": "flex-part",
                    "after": "flex-part",
                    "after-finite": "flex-part",
                    "shared": "forms-repeat",
                    "both": "forms-additive",
                    "plus": "forms-additive",
                    "plus-repeat": "forms-additive",
                    "series-prep": "forms-additive",
                    "series-plus": "forms-additive",
                    "series-prep-plus": "forms-additive",
                    "actions": "forms-additive",
                }.get(r.kind)
                if check and not care.valid(replace(e, kind=check)):
                    continue
                yield e


def _proposals(text: str, folder: Path, *, strict: bool) -> list[Edit]:
    folder = Path(folder)
    if (
        not text
        or not _RUS.search(text)
        or not (folder / "parser" / "russian-syntagrus.udpipe").is_file()
    ):
        return []
    raw = list(_edits(text, folder, strict))
    if not strict:
        return raw
    seen = {}
    return [e for e in sorted(raw, key=lambda v: (v.start, v.cost, v.text)) if not _echo(text, e, seen)]


def edits(text: str, folder: Path) -> list[Edit]:
    """Experimental alternatives only, meant to be added before native.prepare.

    Reuse a meaning_syntax.parse_session when combining writer-side sources.
    The separate pre-filtered ablation is exposed only to research scripts.
    """
    return _proposals(text, folder, strict=True)
